#!/usr/bin/env python3
"""Lokaler Tailscale-HTTP-Server für Whisper + LoRA mit automatischem Trainings-Mitschnitt."""

from __future__ import annotations

import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import argparse
import datetime as dt
import email.parser
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_ADAPTER = "models/lora-adapter"
DEFAULT_INBOX = "data/inbox"
SAMPLE_RATE = 16000


def detect_tailscale_ip() -> str:
    if shutil.which("tailscale"):
        try:
            res = subprocess.run(
                ["tailscale", "ip", "-4"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            ip = res.stdout.strip().splitlines()[0].strip() if res.stdout.strip() else ""
            if ip:
                return ip
        except Exception:
            pass
    return "127.0.0.1"


def normalize_audio_to_wav(raw_bytes: bytes, suffix: str = ".bin") -> tuple[np.ndarray, float, Path | None]:
    """Wandelt Audio (WAV/OGG/WebM/MP3/M4A/...) in 16 kHz Mono float32 um."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
        tmp_in.write(raw_bytes)
        in_path = Path(tmp_in.name)

    tmp_wav: Path | None = None
    try:
        try:
            audio, sr = sf.read(in_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr == SAMPLE_RATE:
                out_wav = Path(tempfile.mktemp(suffix=".wav"))
                sf.write(out_wav, audio, SAMPLE_RATE, subtype="PCM_16")
                return audio, len(audio) / float(SAMPLE_RATE), out_wav
        except Exception:
            pass

        if not shutil.which("ffmpeg"):
            raise RuntimeError("Audio konnte nicht gelesen werden und ffmpeg fehlt.")

        tmp_wav = Path(tempfile.mktemp(suffix=".wav"))
        proc = subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(in_path),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                "-sample_fmt",
                "s16",
                str(tmp_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not tmp_wav.exists():
            raise RuntimeError(f"ffmpeg fehlgeschlagen: {proc.stderr.strip()}")

        audio, sr = sf.read(tmp_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, len(audio) / float(sr), tmp_wav
    finally:
        if in_path.exists():
            in_path.unlink()


def parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[str | None, bytes]]:
    """Parst multipart/form-data über die Standardbibliothek (ohne cgi-Modul)."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = email.parser.BytesParser().parsebytes(header_bytes + body)
    fields: dict[str, tuple[str | None, bytes]] = {}
    if not msg.is_multipart():
        return fields
    for part in msg.walk():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        fields[name] = (filename, payload)
    return fields


class WhisperServiceState:
    def __init__(
        self,
        model_name: str,
        adapter_dir: Path,
        inbox_dir: Path,
        capture: bool,
        token: str | None,
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.capture = capture
        self.inbox_dir = inbox_dir
        self.inbox_audio_dir = inbox_dir / "audio"
        self.inbox_jsonl = inbox_dir / "inbox.jsonl"
        self.token = token
        self.gpu_lock = threading.Lock()
        self.file_lock = threading.Lock()

        if self.capture:
            self.inbox_audio_dir.mkdir(parents=True, exist_ok=True)

        print(f"Lade Basismodell + LoRA auf {self.device} ({self.dtype}) ...")
        self.processor = WhisperProcessor.from_pretrained(
            model_name, language="German", task="transcribe"
        )
        base_model = WhisperForConditionalGeneration.from_pretrained(
            model_name, dtype=self.dtype
        )
        if adapter_dir.exists():
            print(f"Verschmelze LoRA-Adapter im Speicher: {adapter_dir}")
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            self.model = peft_model.merge_and_unload()
        else:
            print(f"WARNUNG: Adapter nicht gefunden ({adapter_dir}). Nutze Basismodell.")
            self.model = base_model

        self.model.config.use_cache = True
        self.model.generation_config.language = "german"
        self.model.generation_config.task = "transcribe"
        self.model.generation_config.forced_decoder_ids = None
        self.model.to(self.device)
        self.model.eval()
        print("Modell bereit.")

    def count_inbox(self) -> int:
        if not self.inbox_jsonl.exists():
            return 0
        with self.inbox_jsonl.open("r", encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())

    def transcribe(self, audio: np.ndarray) -> str:
        features = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.to(device=self.device, dtype=self.dtype)
        with self.gpu_lock, torch.no_grad():
            ids = self.model.generate(
                input_features=features,
                language="german",
                task="transcribe",
                max_new_tokens=225,
            )
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def save_capture(self, wav_path: Path, text: str, duration: float, source: str) -> str:
        ts = dt.datetime.now(dt.timezone.utc)
        cap_id = f"cap_{ts.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        target_wav = self.inbox_audio_dir / f"{cap_id}.wav"
        with self.file_lock:
            shutil.move(str(wav_path), str(target_wav))
            entry = {
                "id": cap_id,
                "audio": str(target_wav),
                "text": text,
                "duration": round(duration, 3),
                "source": source,
                "timestamp": ts.isoformat(),
            }
            with self.inbox_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return cap_id


def make_handler(state: WhisperServiceState):
    class WhisperHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            print(f"[{self.address_string()}] {fmt % args}", flush=True)

        def send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def send_text(self, status: int, text: str) -> None:
            raw = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def authorized(self) -> bool:
            if not state.token:
                return True
            auth = self.headers.get("Authorization", "")
            return auth == f"Bearer {state.token}"

        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] != "/health":
                self.send_json(404, {"error": "not_found"})
                return
            self.send_json(
                200,
                {
                    "status": "ok",
                    "device": state.device,
                    "capture": state.capture,
                    "inbox_count": state.count_inbox(),
                },
            )

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/transcribe", "/v1/audio/transcriptions"):
                self.send_json(404, {"error": "not_found"})
                return
            if not self.authorized():
                self.send_json(401, {"error": "unauthorized"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                self.send_json(400, {"error": "empty_body"})
                return
            body = self.rfile.read(length)
            content_type = self.headers.get("Content-Type", "")
            source = self.headers.get("X-Source", "remote").strip() or "remote"
            response_format = "json"
            audio_bytes = body
            suffix = ".wav"

            if "multipart/form-data" in content_type.lower():
                fields = parse_multipart(content_type, body)
                if "file" not in fields:
                    self.send_json(400, {"error": "missing_file_field"})
                    return
                filename, audio_bytes = fields["file"]
                if filename:
                    ext = Path(filename).suffix.lower()
                    if ext:
                        suffix = ext
                if "response_format" in fields:
                    response_format = fields["response_format"][1].decode("utf-8", errors="ignore").strip().lower() or "json"
                if "source" in fields:
                    s_val = fields["source"][1].decode("utf-8", errors="ignore").strip()
                    if s_val:
                        source = s_val

            wav_path: Path | None = None
            try:
                audio, duration, wav_path = normalize_audio_to_wav(audio_bytes, suffix=suffix)
                if duration < 0.1:
                    self.send_json(400, {"error": "audio_too_short"})
                    return
                text = state.transcribe(audio)
                cap_id: str | None = None
                if state.capture and wav_path is not None and 0.4 <= duration <= 30.0 and text:
                    cap_id = state.save_capture(wav_path, text, duration, source)
                    wav_path = None
                if path == "/v1/audio/transcriptions" and response_format == "text":
                    self.send_text(200, text)
                    return
                payload = {"text": text, "duration": round(duration, 3)}
                if cap_id:
                    payload["id"] = cap_id
                self.send_json(200, payload)
            except Exception as exc:
                self.send_json(500, {"error": str(exc)})
            finally:
                if wav_path is not None and wav_path.exists():
                    wav_path.unlink()

    return WhisperHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Whisper LoRA HTTP-Server (Tailscale + Mitschnitt)")
    parser.add_argument("--host", default=None, help="Bind-Adresse (Standard: Tailscale-IP)")
    parser.add_argument("--port", type=int, default=8765, help="Port")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Basismodell")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Pfad zum LoRA-Adapter")
    parser.add_argument("--inbox", default=DEFAULT_INBOX, help="Ordner für mitgeschnittene Diktate")
    parser.add_argument("--no-capture", action="store_true", help="Mitschnitt abschalten")
    parser.add_argument("--token", default=os.environ.get("WHISPER_SERVER_TOKEN"), help="Optionaler Bearer-Token")
    args = parser.parse_args()

    host = args.host or detect_tailscale_ip()
    state = WhisperServiceState(
        model_name=args.model,
        adapter_dir=Path(args.adapter),
        inbox_dir=Path(args.inbox),
        capture=not args.no_capture,
        token=args.token,
    )

    server = ThreadingHTTPServer((host, args.port), make_handler(state))
    print(f"Server läuft: http://{host}:{args.port}")
    print(f"Mitschnitt:   {'aktiv -> ' + str(state.inbox_dir) if state.capture else 'aus'}")
    print("Beenden mit Strg+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer gestoppt.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
