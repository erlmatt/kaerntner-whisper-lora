#!/usr/bin/env python3
"""Interaktiver PipeWire-Recorder für Kärntnerisch-Audio mit hochdeutschem Zieltext."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

PROMPTS_FILE = Path("prompts.jsonl")
METADATA_FILE = Path("data/metadata.jsonl")
AUDIO_DIR = Path("data/audio")
SAMPLE_RATE = 16000


def detect_recorder() -> list[str]:
    if shutil.which("pw-record"):
        return [
            "pw-record",
            f"--rate={SAMPLE_RATE}",
            "--channels=1",
            "--format=s16",
        ]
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


def detect_player() -> list[str] | None:
    if shutil.which("pw-play"):
        return ["pw-play"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
    return None


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit(f"FEHLER: Ungültiges JSON in {path} Zeile {line_no}: {exc}")
    return entries


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def print_stats(metadata: list[dict], total_prompts: int) -> None:
    count = len(metadata)
    total_sec = sum(float(item.get("duration", 0.0)) for item in metadata)
    cats = Counter(item.get("category", "frei") for item in metadata)

    print(f"Aufnahmen: {count} (Vorlagen gesamt: {total_prompts})")
    print(f"Dauer:     {format_duration(total_sec)} min ({total_sec:.1f} s)")
    if cats:
        parts = [f"{k}: {v}" for k, v in sorted(cats.items())]
        print("Kategorien: " + " | ".join(parts))

    print("\nMeilensteine:")
    print(f"  50  Sätze: erster Test  {'[OK]' if count >= 50 else '[offen]'}")
    print(f"  150 Sätze: gut          {'[OK]' if count >= 150 else '[offen]'}")
    print(f"  300 Sätze: sehr gut     {'[OK]' if count >= 300 else '[offen]'}")


def inspect_wav(path: Path) -> tuple[float, float, float]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) == 0:
        return 0.0, 0.0, 0.0
    duration = len(audio) / float(sr)
    rms = float(np.sqrt(np.mean(audio * audio)))
    peak = float(np.max(np.abs(audio)))
    return duration, rms, peak


def record_once(recorder_cmd: list[str], target_path: Path) -> None:
    cmd = [*recorder_cmd, str(target_path)]
    input("Enter drücken zum Starten der Aufnahme ... ")
    print("[AUFNAHME LÄUFT — Enter zum Stoppen]")
    proc = subprocess.Popen(
        cmd,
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

    stderr = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
    if not target_path.exists() or target_path.stat().st_size <= 44:
        print(f"WARNUNG: Keine Audiodaten gespeichert. {stderr}")


def play_wav(player_cmd: list[str] | None, path: Path) -> None:
    if player_cmd is None:
        print("WARNUNG: Kein Abspielprogramm (pw-play/ffplay) gefunden.")
        return
    subprocess.run([*player_cmd, str(path)], check=False)


def append_metadata(entry: dict) -> None:
    METADATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with METADATA_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def next_free_id(metadata: list[dict]) -> str:
    max_num = 0
    for item in metadata:
        item_id = str(item.get("id", ""))
        if item_id.startswith("f") and item_id[1:].isdigit():
            max_num = max(max_num, int(item_id[1:]))
    return f"f{max_num + 1:03d}"


def check_warnings(duration: float, peak: float) -> list[str]:
    warnings: list[str] = []
    if duration < 0.6:
        warnings.append(f"Sehr kurz ({duration:.1f} s). Mindestens 0.6 s empfohlen.")
    if duration > 28.0:
        warnings.append(f"Sehr lang ({duration:.1f} s). Maximal 28 s empfohlen.")
    if peak < 0.03:
        warnings.append(f"Sehr leise (Peak {peak:.3f}). Mikrofon näher stellen.")
    if peak >= 0.99:
        warnings.append(f"Übersteuert (Peak {peak:.3f}). Mikrofonpegel senken.")
    return warnings


def record_item(
    item_id: str,
    category: str,
    text: str,
    is_free: bool,
    recorder_cmd: list[str],
    player_cmd: list[str] | None,
    metadata: list[dict],
) -> str:
    """Nimmt einen Eintrag auf. Rückgabe: 'saved', 'skip', 'free', 'quit'."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    current_text = text

    while True:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            record_once(recorder_cmd, tmp_path)
            if not tmp_path.exists() or tmp_path.stat().st_size <= 44:
                choice = input("[r] Neu versuchen  [s] Überspringen  [q] Beenden > ").strip().lower()
                if choice == "q":
                    return "quit"
                if choice == "s":
                    return "skip"
                continue

            duration, rms, peak = inspect_wav(tmp_path)
            print(f"Aufnahme: {duration:.2f} s | Pegel RMS {rms:.3f} | Peak {peak:.3f}")
            for warn in check_warnings(duration, peak):
                print(f"WARNUNG: {warn}")

            if is_free and not current_text:
                while not current_text:
                    entered = input("Zieltext auf Hochdeutsch eingeben (oder 'q' zum Verwerfen): ").strip()
                    if entered.lower() == "q":
                        return "skip"
                    current_text = entered

            while True:
                print(
                    "[Enter] Speichern  [p] Anhören  [r] Neu  [e] Zieltext ändern  "
                    "[s] Überspringen  [f] Freier Satz  [q] Beenden"
                )
                action = input("> ").strip().lower()

                if action == "":
                    final_path = AUDIO_DIR / f"{item_id}.wav"
                    shutil.move(str(tmp_path), str(final_path))
                    entry = {
                        "id": item_id,
                        "audio": str(final_path),
                        "text": current_text,
                        "duration": round(duration, 3),
                        "category": category,
                    }
                    append_metadata(entry)
                    metadata.append(entry)
                    print(f"Gespeichert: {final_path}")
                    return "saved"

                if action == "p":
                    play_wav(player_cmd, tmp_path)
                elif action == "r":
                    break
                elif action == "e":
                    edited = input(f"Neuer Zieltext [{current_text}]: ").strip()
                    if edited:
                        current_text = edited
                        print(f"Zieltext geändert: {current_text}")
                elif action == "s":
                    return "skip"
                elif action == "f":
                    return "free"
                elif action == "q":
                    return "quit"
                else:
                    print("Unbekannte Eingabe.")
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="PipeWire-Aufnahme für Kärntnerisch-Training")
    parser.add_argument("--stats", action="store_true", help="Aufnahmestand anzeigen")
    parser.add_argument("--free", action="store_true", help="Direkt im freien Modus aufnehmen")
    parser.add_argument(
        "--category",
        choices=["ki", "dialekt", "alltag", "zahlen"],
        help="Nur eine Kategorie aufnehmen",
    )
    args = parser.parse_args()

    prompts = load_jsonl(PROMPTS_FILE)
    metadata = load_jsonl(METADATA_FILE)

    if args.stats:
        print_stats(metadata, len(prompts))
        return

    recorder_cmd = detect_recorder()
    player_cmd = detect_player()

    if args.free:
        print("Freier Aufnahmemodus aktiv. Sprich natürlich auf Kärntnerisch.")
        while True:
            item_id = next_free_id(metadata)
            total_sec = sum(float(item.get("duration", 0.0)) for item in metadata)
            print(f"\n[{len(metadata)} gespeichert | {format_duration(total_sec)} min | Kategorie: frei | ID: {item_id}]")
            result = record_item(item_id, "frei", "", True, recorder_cmd, player_cmd, metadata)
            if result == "quit":
                break
        print_stats(metadata, len(prompts))
        return

    if not prompts:
        sys.exit(f"FEHLER: Keine Vorlagen in {PROMPTS_FILE} gefunden.")

    recorded_ids = {str(item["id"]) for item in metadata}
    pending = [
        p
        for p in prompts
        if str(p["id"]) not in recorded_ids
        and (args.category is None or p.get("category") == args.category)
    ]

    if not pending:
        print("Alle ausgewählten Sätze sind bereits aufgenommen.")
        print_stats(metadata, len(prompts))
        return

    idx = 0
    while idx < len(pending):
        prompt = pending[idx]
        total_sec = sum(float(item.get("duration", 0.0)) for item in metadata)
        done_count = len(metadata)
        print("\n" + "=" * 60)
        print(
            f"[{done_count + 1}/{len(prompts)} | {format_duration(total_sec)} min | "
            f"Kategorie: {prompt.get('category', 'alltag')} | ID: {prompt['id']}]"
        )
        print("Sprich natürlich auf Kärntnerisch.")
        print(f"\n  {prompt['text']}\n")

        result = record_item(
            str(prompt["id"]),
            str(prompt.get("category", "alltag")),
            str(prompt["text"]),
            False,
            recorder_cmd,
            player_cmd,
            metadata,
        )
        if result == "quit":
            break
        if result == "free":
            free_id = next_free_id(metadata)
            print(f"\n[Freier Satz | ID: {free_id}]")
            free_res = record_item(free_id, "frei", "", True, recorder_cmd, player_cmd, metadata)
            if free_res == "quit":
                break
            continue
        idx += 1

    print("\nAufnahme beendet.")
    print_stats(metadata, len(prompts))


if __name__ == "__main__":
    main()
