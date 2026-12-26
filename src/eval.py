#!/usr/bin/env python3
"""Vergleicht Basis-Whisper und trainierten LoRA-Adapter auf Validierungsaufnahmen."""

from __future__ import annotations

import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import argparse
import json
import re
import sys
from pathlib import Path

import jiwer
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_DATA = "data/metadata.jsonl"
DEFAULT_ADAPTER = "models/lora-adapter"
DEFAULT_SPLIT = "models/split.json"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\säöüß]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_audio(path: Path) -> "np.ndarray":
    import numpy as np

    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        target_len = int(round(len(audio) * 16000 / sr))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio


def load_entries(data_path: Path, split_path: Path, use_all: bool) -> list[dict]:
    if not data_path.exists():
        sys.exit(f"FEHLER: Datendatei fehlt: {data_path}")
    entries: list[dict] = []
    with data_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if Path(item["audio"]).exists():
                entries.append(item)

    if not entries:
        sys.exit("FEHLER: Keine gültigen Audio-Einträge gefunden.")

    if use_all:
        return entries

    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        val_ids = set(str(i) for i in split.get("val_ids", []))
        selected = [item for item in entries if str(item["id"]) in val_ids]
        if selected:
            return selected

    print(f"WARNUNG: {split_path} nicht gefunden. Prüfe alle {len(entries)} Aufnahmen.")
    return entries


def transcribe_all(
    model: WhisperForConditionalGeneration | PeftModel,
    processor: WhisperProcessor,
    entries: list[dict],
    device: str,
    dtype: torch.dtype,
) -> list[str]:
    outputs: list[str] = []
    model.eval()
    with torch.no_grad():
        for item in entries:
            audio = load_audio(Path(item["audio"]))
            features = processor.feature_extractor(
                audio, sampling_rate=16000, return_tensors="pt"
            ).input_features
            features = features.to(device=device, dtype=dtype)
            generated = model.generate(
                input_features=features,
                language="german",
                task="transcribe",
                max_new_tokens=225,
            )
            text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            outputs.append(text)
    return outputs


def compute_wer_pair(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    norm_refs = [normalize_text(r) for r in refs]
    norm_hyps = [normalize_text(h) for h in hyps]
    # Leere Referenzen filtern
    pairs = [(r, h) for r, h in zip(norm_refs, norm_hyps) if r]
    wer_norm = jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs]) * 100.0 if pairs else 0.0
    exact_pairs = [(r.strip(), h.strip()) for r, h in zip(refs, hyps) if r.strip()]
    wer_exact = (
        jiwer.wer([p[0] for p in exact_pairs], [p[1] for p in exact_pairs]) * 100.0
        if exact_pairs
        else 0.0
    )
    return wer_norm, wer_exact


def main() -> None:
    parser = argparse.ArgumentParser(description="Bewertet Basis-Whisper gegen LoRA-Adapter")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Basismodell")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Metadaten-JSONL")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Pfad zum LoRA-Adapter")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="Pfad zu split.json")
    parser.add_argument("--all", action="store_true", help="Alle Aufnahmen statt nur Validierung prüfen")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter)
    if not adapter_dir.exists():
        sys.exit(f"FEHLER: LoRA-Adapter nicht gefunden: {adapter_dir}. Zuerst ./run.sh train ausführen.")

    entries = load_entries(Path(args.data), Path(args.split), args.all)
    refs = [str(item["text"]) for item in entries]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Gerät: {device} ({dtype}) | Prüfe {len(entries)} Aufnahmen")

    processor = WhisperProcessor.from_pretrained(args.model, language="German", task="transcribe")
    base_model = WhisperForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype
    ).to(device)
    base_model.generation_config.language = "german"
    base_model.generation_config.task = "transcribe"
    base_model.generation_config.forced_decoder_ids = None

    print("Transkribiere mit Basismodell ...")
    base_preds = transcribe_all(base_model, processor, entries, device, dtype)

    print(f"Lade LoRA-Adapter aus {adapter_dir} ...")
    lora_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
    print("Transkribiere mit LoRA-Adapter ...")
    lora_preds = transcribe_all(lora_model, processor, entries, device, dtype)

    print("\n" + "=" * 60)
    for item, ref, base_out, lora_out in zip(entries, refs, base_preds, lora_preds):
        print(f"[{item['id']}]")
        print(f"  Soll:  {ref}")
        print(f"  Basis: {base_out}")
        print(f"  LoRA:  {lora_out}")
        print()

    base_norm, base_exact = compute_wer_pair(refs, base_preds)
    lora_norm, lora_exact = compute_wer_pair(refs, lora_preds)

    print("=" * 60)
    print(f"WER Basis (normalisiert): {base_norm:.1f}% | (exakt): {base_exact:.1f}%")
    print(f"WER LoRA  (normalisiert): {lora_norm:.1f}% | (exakt): {lora_exact:.1f}%")
    diff = base_norm - lora_norm
    if diff > 0:
        print(f"Verbesserung: {diff:.1f} Prozentpunkte weniger Fehler.")
    elif diff < 0:
        print(f"Hinweis: LoRA liegt {-diff:.1f} Prozentpunkte über Basis. Mehr Aufnahmen helfen.")
    else:
        print("Ergebnis gleichauf mit Basismodell.")


if __name__ == "__main__":
    main()
