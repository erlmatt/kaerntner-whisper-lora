#!/usr/bin/env python3
"""Prüfwerkzeug: übernimmt geprüfte Mitschnitte aus data/inbox/ in data/metadata.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import soundfile as sf

DEFAULT_INBOX = "data/inbox/inbox.jsonl"
DEFAULT_METADATA = "data/metadata.jsonl"
AUDIO_DIR = Path("data/audio")
HEX_DIR = Path.home() / ".local/share/hex"
HEX_REVIEWED_FILE = Path("data/reviewed_hex_ids.json")


def detect_player() -> list[str] | None:
    if shutil.which("pw-play"):
        return ["pw-play"]
    if shutil.which("ffplay"):
        return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
    return None


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def append_jsonl(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def load_hex_candidates(metadata_ids: set[str]) -> list[dict]:
    history_path = HEX_DIR / "history.json"
    if not history_path.exists():
        return []
    reviewed_ids: set[str] = set()
    if HEX_REVIEWED_FILE.exists():
        try:
            reviewed_ids = set(json.loads(HEX_REVIEWED_FILE.read_text(encoding="utf-8")))
        except Exception:
            reviewed_ids = set()

    try:
        raw = json.loads(history_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    entries = raw.get("entries", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []

    found: list[dict] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        item_id = f"hex_{item.get('id', '')}"
        if not item.get("id") or item_id in metadata_ids or item_id in reviewed_ids:
            continue
        # Audio-Pfad aus Eintrag oder bekanntem Ordner suchen
        candidates: list[Path] = []
        for key in ("audio_path", "audio", "recording_path", "wav_path"):
            val = item.get(key)
            if isinstance(val, str) and val:
                p = Path(val)
                if not p.is_absolute():
                    p = HEX_DIR / p
                candidates.append(p)
        for sub in ("recordings", "audio", "history"):
            for ext in ("wav", "flac", "ogg", "m4a", "mp3"):
                candidates.append(HEX_DIR / sub / f"{item['id']}.{ext}")
        audio_path = next((p for p in candidates if p.exists()), None)
        if audio_path is None:
            continue
        text = str(item.get("raw_text") or item.get("final_text") or "").strip()
        if not text:
            continue
        try:
            info = sf.info(audio_path)
            duration = float(info.duration)
        except Exception:
            duration = 0.0
        found.append(
            {
                "id": item_id,
                "audio": str(audio_path),
                "text": text,
                "duration": round(duration, 3),
                "source": "hex",
                "from_hex": True,
            }
        )
    return found


def mark_hex_reviewed(item_id: str) -> None:
    reviewed: set[str] = set()
    if HEX_REVIEWED_FILE.exists():
        try:
            reviewed = set(json.loads(HEX_REVIEWED_FILE.read_text(encoding="utf-8")))
        except Exception:
            reviewed = set()
    reviewed.add(item_id)
    HEX_REVIEWED_FILE.parent.mkdir(parents=True, exist_ok=True)
    HEX_REVIEWED_FILE.write_text(json.dumps(sorted(reviewed), indent=2) + "\n", encoding="utf-8")


def convert_or_copy_to_16k(src: Path, dst: Path) -> float:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    try:
        info = sf.info(src)
        if info.samplerate == 16000 and info.channels == 1 and src.suffix.lower() == ".wav":
            shutil.copy2(src, dst)
            return float(info.duration)
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(src),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-sample_fmt",
                "s16",
                str(dst),
            ],
            check=True,
        )
        return float(sf.info(dst).duration)
    shutil.copy2(src, dst)
    return float(sf.info(dst).duration)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prüft mitgeschnittene Diktate für Version 2")
    parser.add_argument("--inbox", default=DEFAULT_INBOX, help="Pfad zur inbox.jsonl")
    parser.add_argument("--metadata", default=DEFAULT_METADATA, help="Pfad zur metadata.jsonl")
    parser.add_argument("--from-hex", action="store_true", help="Auch Hex-Aufnahmen einlesen")
    parser.add_argument("--stats", action="store_true", help="Nur Anzahl offener Aufnahmen zeigen")
    args = parser.parse_args()

    inbox_path = Path(args.inbox)
    metadata_path = Path(args.metadata)
    metadata = load_jsonl(metadata_path)
    metadata_ids = {str(item.get("id", "")) for item in metadata}

    inbox_items = [item for item in load_jsonl(inbox_path) if Path(item.get("audio", "")).exists()]
    hex_items = load_hex_candidates(metadata_ids) if args.from_hex else []

    all_items = inbox_items + hex_items
    total_sec = sum(float(i.get("duration", 0.0)) for i in all_items)

    if args.stats:
        print(f"Offen in Inbox: {len(inbox_items)} | Hex: {len(hex_items)} | Dauer: {total_sec:.1f} s")
        print(f"Gespeichert in {metadata_path}: {len(metadata)} Aufnahmen")
        return

    if not all_items:
        print("Keine offenen Mitschnitte vorhanden.")
        return

    player = detect_player()
    remaining_inbox = list(inbox_items)
    accepted = 0
    discarded = 0

    for idx, item in enumerate(all_items, start=1):
        audio_path = Path(item["audio"])
        text = str(item.get("text", "")).strip()
        duration = float(item.get("duration", 0.0))
        source = str(item.get("source", "inbox"))
        item_id = str(item["id"])
        is_hex = bool(item.get("from_hex"))

        print("\n" + "=" * 60)
        print(f"[{idx}/{len(all_items)} | {duration:.1f} s | Quelle: {source} | ID: {item_id}]")
        print(f"Erkannt: {text}")

        while True:
            print("[Enter] Übernehmen  [e] Korrigieren  [p] Anhören  [d] Verwerfen  [s] Überspringen  [q] Beenden")
            action = input("> ").strip().lower()

            if action == "p":
                if player:
                    subprocess.run([*player, str(audio_path)], check=False)
                else:
                    print("WARNUNG: Kein Abspielprogramm (pw-play/ffplay) gefunden.")
                continue

            if action == "e":
                edited = input(f"Korrigierter Text [{text}]: ").strip()
                if edited:
                    text = edited
                    print(f"Neu: {text}")
                continue

            if action == "":
                dst_wav = AUDIO_DIR / f"{item_id}.wav"
                final_dur = convert_or_copy_to_16k(audio_path, dst_wav)
                entry = {
                    "id": item_id,
                    "audio": str(dst_wav),
                    "text": text,
                    "duration": round(final_dur, 3),
                    "category": source,
                }
                append_jsonl(metadata_path, entry)
                if is_hex:
                    mark_hex_reviewed(item_id)
                else:
                    if audio_path.exists():
                        audio_path.unlink()
                    remaining_inbox = [r for r in remaining_inbox if r.get("id") != item_id]
                    write_jsonl_atomic(inbox_path, remaining_inbox)
                accepted += 1
                print(f"Übernommen: {dst_wav}")
                break

            if action == "d":
                if is_hex:
                    mark_hex_reviewed(item_id)
                else:
                    if audio_path.exists():
                        audio_path.unlink()
                    remaining_inbox = [r for r in remaining_inbox if r.get("id") != item_id]
                    write_jsonl_atomic(inbox_path, remaining_inbox)
                discarded += 1
                print("Verworfen.")
                break

            if action == "s":
                break

            if action == "q":
                print(f"\nBeendet. Übernommen: {accepted} | Verworfen: {discarded}")
                return

            print("Unbekannte Eingabe.")

    print(f"\nPrüfung abgeschlossen. Übernommen: {accepted} | Verworfen: {discarded}")


if __name__ == "__main__":
    main()
