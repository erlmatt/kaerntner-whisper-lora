#!/usr/bin/env python3
"""Eigenständiger Laptop-Client für den Kärntnerisch-Whisper-Server (nur Stdlib)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_SERVER = os.environ.get("WHISPER_SERVER_URL", "http://127.0.0.1:8765")
PID_FILE = Path("/tmp/kaerntner_dictate.pid")
WAV_FILE = Path("/tmp/kaerntner_dictate.wav")
SAMPLE_RATE = 16000


def detect_recorder() -> list[str]:
    if shutil.which("pw-record"):
        return ["pw-record", f"--rate={SAMPLE_RATE}", "--channels=1", "--format=s16"]
    if shutil.which("arecord"):
        return ["arecord", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1"]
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
    sys.exit("FEHLER: Kein Aufnahmeprogramm gefunden (pw-record, arecord oder ffmpeg).")


def notify(title: str, body: str) -> None:
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", title, body], check=False)


def copy_to_clipboard(text: str) -> bool:
    if shutil.which("wl-copy"):
        subprocess.run(["wl-copy"], input=text.encode("utf-8"), check=False)
        return True
    if shutil.which("xclip"):
        subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"), check=False)
        return True
    if shutil.which("xsel"):
        subprocess.run(["xsel", "--clipboard", "--input"], input=text.encode("utf-8"), check=False)
        return True
    return False


def try_paste() -> None:
    if shutil.which("wtype"):
        subprocess.run(["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"], check=False)
    elif shutil.which("xdotool"):
        subprocess.run(["xdotool", "key", "ctrl+v"], check=False)
    elif shutil.which("ydotool"):
        subprocess.run(["ydotool", "key", "29:1", "47:1", "47:0", "29:0"], check=False)


def upload_wav(server: str, wav_path: Path, source: str, token: str | None) -> str:
    url = server.rstrip("/") + "/transcribe"
    data = wav_path.read_bytes()
    headers = {
        "Content-Type": "audio/wav",
        "X-Source": source,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return str(payload.get("text", "")).strip()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        sys.exit(f"FEHLER Server HTTP {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        sys.exit(f"FEHLER Verbindung zu {url} fehlgeschlagen: {exc.reason}")


def stop_pid(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        return
    import time

    for _ in range(50):
        try:
            os.kill(pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def handle_toggle(args: argparse.Namespace) -> None:
    if PID_FILE.exists():
        raw_pid = PID_FILE.read_text(encoding="utf-8").strip()
        PID_FILE.unlink(missing_ok=True)
        if raw_pid.isdigit():
            stop_pid(int(raw_pid))
        if not WAV_FILE.exists() or WAV_FILE.stat().st_size <= 44:
            notify("Whisper", "Keine Audiodaten aufgenommen.")
            WAV_FILE.unlink(missing_ok=True)
            return
        try:
            text = upload_wav(args.server, WAV_FILE, args.source, args.token)
        finally:
            WAV_FILE.unlink(missing_ok=True)
        if text:
            copied = copy_to_clipboard(text)
            if args.paste:
                try_paste()
            print(text)
            hint = " (kopiert)" if copied else ""
            notify("Whisper" + hint, text)
        else:
            notify("Whisper", "Kein Text erkannt.")
        return

    recorder = detect_recorder()
    WAV_FILE.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [*recorder, str(WAV_FILE)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    notify("Whisper", "Aufnahme läuft ...")
    print("Aufnahme gestartet. Erneut aufrufen zum Stoppen.")


def record_interactive(recorder: list[str], target_path: Path) -> bool:
    inp = input("\nEnter für Aufnahme starten ('q' zum Beenden) > ").strip().lower()
    if inp == "q":
        return False
    print("[AUFNAHME LÄUFT — Enter zum Stoppen]")
    proc = subprocess.Popen(
        [*recorder, str(target_path)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Laptop-Diktat-Client für Kärntnerisch-Whisper-Server")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="Server-URL")
    parser.add_argument("--token", default=os.environ.get("WHISPER_SERVER_TOKEN"), help="Optionaler Bearer-Token")
    parser.add_argument("--source", default="laptop", help="Quellname für Mitschnitt")
    parser.add_argument("--toggle", action="store_true", help="Hotkey-Umschaltmodus (Start/Stop)")
    parser.add_argument("--paste", action="store_true", help="Nach Kopieren direkt einfügen (Strg+V)")
    parser.add_argument("--once", action="store_true", help="Einmal diktieren und beenden")
    args = parser.parse_args()

    if args.toggle:
        handle_toggle(args)
        return

    recorder = detect_recorder()
    print(f"Verbunden mit Server: {args.server}")

    while True:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            if not record_interactive(recorder, tmp_path):
                break
            text = upload_wav(args.server, tmp_path, args.source, args.token)
            copied = copy_to_clipboard(text) if text else False
            if text and args.paste:
                try_paste()
            print(f"Text: {text}" + ("  [in Zwischenablage]" if copied else ""))
        finally:
            tmp_path.unlink(missing_ok=True)
        if args.once:
            break


if __name__ == "__main__":
    main()
