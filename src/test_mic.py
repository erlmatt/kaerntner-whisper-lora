#!/usr/bin/env python3
"""Live-Mikrofontest: vergleicht Basis-Whisper mit LoRA-Adapter oder faster-whisper."""

from __future__ import annotations

import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import argparse
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_ADAPTER = "models/lora-adapter"
DEFAULT_FASTER = "models/faster-whisper"
SAMPLE_RATE = 16000


def detect_recorder() -> list[str]:
    if shutil.which("pw-record"):
        return ["pw-record", f"--rate={SAMPLE_RATE}", "--channels=1", "--format=s16"]
    if shutil.which("ffmpeg"):
        return [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "pulse",
            "-i",
            "default",
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            "-y",
        ]
    sys.exit("FEHLER: Weder pw-record noch ffmpeg gefunden.")


def record_clip(recorder_cmd: list[str], target_path: Path) -> bool:
    inp = input("\nEnter für Aufnahme starten ('q' zum Beenden) > ").strip().lower()
    if inp == "q":
        return False
    print("[AUFNAHME LÄUFT — Enter zum Stoppen]")
    proc = subprocess.Popen(
        [*recorder_cmd, str(target_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        input()
    except KeyboardInterrupt:
        pass
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=3)
    return target_path.exists() and target_path.stat().st_size > 44


def load_audio(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        target_len = int(round(len(audio) * SAMPLE_RATE / sr))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio


def transcribe_hf(model, processor, audio: np.ndarray, device: str, dtype: torch.dtype) -> str:
    features = processor.feature_extractor(
        audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_features.to(device=device, dtype=dtype)
    with torch.no_grad():
        ids = model.generate(
            input_features=features,
            language="german",
            task="transcribe",
            max_new_tokens=225,
        )
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def run_faster_mode(recorder_cmd: list[str], faster_dir: Path) -> None:
    if not faster_dir.exists():
        sys.exit(f"FEHLER: faster-whisper Modell fehlt: {faster_dir}. Zuerst ./run.sh export ausführen.")
    from faster_whisper import WhisperModel

    print(f"Lade faster-whisper auf CPU (int8): {faster_dir}")
    fw_model = WhisperModel(str(faster_dir), device="cpu", compute_type="int8")

    while True:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            if not record_clip(recorder_cmd, tmp_path):
                break
            segments, _ = fw_model.transcribe(str(tmp_path), language="de")
            text = " ".join(seg.text.strip() for seg in segments).strip()
            print(f"faster-whisper: {text}")
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


def run_compare_mode(recorder_cmd: list[str], model_name: str, adapter_dir: Path) -> None:
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if not adapter_dir.exists():
        sys.exit(f"FEHLER: LoRA-Adapter fehlt: {adapter_dir}. Zuerst ./run.sh train ausführen.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Lade Basismodell + LoRA auf {device} ({dtype}) ...")

    processor = WhisperProcessor.from_pretrained(model_name, language="German", task="transcribe")
    base_model = WhisperForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=dtype
    ).to(device)
    base_model.generation_config.language = "german"
    base_model.generation_config.task = "transcribe"
    base_model.generation_config.forced_decoder_ids = None
    base_model.eval()

    lora_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
    lora_model.eval()

    while True:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            if not record_clip(recorder_cmd, tmp_path):
                break
            audio = load_audio(tmp_path)
            with lora_model.disable_adapter():
                base_out = transcribe_hf(lora_model, processor, audio, device, dtype)
            lora_out = transcribe_hf(lora_model, processor, audio, device, dtype)
            print(f"Basis: {base_out}")
            print(f"LoRA:  {lora_out}")
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live-Mikrofontest für Whisper LoRA")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Basismodell")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Pfad zum LoRA-Adapter")
    parser.add_argument("--faster", action="store_true", help="Exportiertes faster-whisper Modell testen")
    parser.add_argument("--faster-dir", default=DEFAULT_FASTER, help="Pfad zu faster-whisper")
    args = parser.parse_args()

    recorder_cmd = detect_recorder()
    if args.faster:
        run_faster_mode(recorder_cmd, Path(args.faster_dir))
    else:
        run_compare_mode(recorder_cmd, args.model, Path(args.adapter))


if __name__ == "__main__":
    main()
