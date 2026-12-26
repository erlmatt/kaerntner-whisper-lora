#!/usr/bin/env python3
"""Trainiert einen LoRA-Adapter für openai/whisper-large-v3-turbo auf AMD ROCm."""

from __future__ import annotations

import os

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

import argparse
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_DATA = "data/metadata.jsonl"
DEFAULT_OUTPUT = "models/lora-adapter"
SAMPLE_RATE = 16000


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\säöüß]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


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


def load_metadata(data_path: Path) -> list[dict]:
    if not data_path.exists():
        sys.exit(f"FEHLER: Datendatei fehlt: {data_path}. Zuerst ./run.sh record ausführen.")

    entries: list[dict] = []
    skipped = 0
    with data_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.exit(f"FEHLER: Ungültiges JSON in {data_path} Zeile {line_no}: {exc}")

            audio_path = Path(str(item.get("audio", "")))
            text = str(item.get("text", "")).strip()
            duration = float(item.get("duration", 0.0))

            if not audio_path.exists() or not text or not (0.4 <= duration <= 30.0):
                skipped += 1
                continue
            entries.append(item)

    if skipped:
        print(f"Hinweis: {skipped} ungültige Einträge übersprungen.")

    if len(entries) < 10:
        sys.exit(
            f"FEHLER: Nur {len(entries)} gültige Aufnahmen vorhanden. "
            "Mindestens 10 sind nötig (empfohlen: 50+)."
        )
    if len(entries) < 50:
        print(
            f"WARNUNG: Nur {len(entries)} Aufnahmen vorhanden. "
            "Für gute Ergebnisse mindestens 50 bis 150 Sätze aufnehmen."
        )
    return entries


def split_entries(
    entries: list[dict], val_ratio: float, seed: int, split_path: Path
) -> tuple[list[dict], list[dict]]:
    indices = list(range(len(entries)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(2, int(round(len(entries) * val_ratio)))
    val_count = min(val_count, max(2, len(entries) - 2))
    val_idx = set(indices[:val_count])

    train_items = [entries[i] for i in range(len(entries)) if i not in val_idx]
    val_items = [entries[i] for i in range(len(entries)) if i in val_idx]

    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_data = {
        "train_ids": [str(item["id"]) for item in train_items],
        "val_ids": [str(item["id"]) for item in val_items],
    }
    split_path.write_text(json.dumps(split_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return train_items, val_items


class WhisperJsonlDataset(Dataset):
    def __init__(self, entries: list[dict], processor: WhisperProcessor) -> None:
        self.entries = entries
        self.processor = processor

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.entries[idx]
        audio = load_audio(Path(item["audio"]))
        input_features = self.processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE
        ).input_features[0]
        labels = self.processor.tokenizer(
            str(item["text"]), truncation=True, max_length=448
        ).input_ids
        return {"input_features": input_features, "labels": labels}


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA-Training für Whisper large-v3-turbo")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Basismodell")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Metadaten-JSONL")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Zielordner für LoRA-Adapter")
    parser.add_argument("--epochs", type=float, default=5.0, help="Anzahl Epochen")
    parser.add_argument("--lr", type=float, default=2e-4, help="Lernrate")
    parser.add_argument("--batch-size", type=int, default=4, help="Batchgröße pro Schritt")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient Accumulation")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA-Rang")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA-Alpha")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validierungsanteil")
    parser.add_argument("--seed", type=int, default=42, help="Zufalls-Seed")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optionales Schrittlimit")
    args = parser.parse_args()

    output_dir = Path(args.output)
    split_path = output_dir.parent / "split.json"
    checkpoints_dir = output_dir.parent / "checkpoints"

    entries = load_metadata(Path(args.data))
    train_items, val_items = split_entries(entries, args.val_ratio, args.seed, split_path)
    print(f"Daten: {len(train_items)} Training | {len(val_items)} Validierung | Split: {split_path}")

    use_gpu = torch.cuda.is_available()
    if use_gpu:
        print(f"GPU aktiv: {torch.cuda.get_device_name(0)} (ROCm fp16)")
    else:
        print("WARNUNG: Keine GPU erkannt. Training läuft auf CPU.")

    processor = WhisperProcessor.from_pretrained(args.model, language="German", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.model)

    model.config.use_cache = False
    model.config.apply_spec_augment = True
    model.generation_config.language = "german"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "v_proj", "k_proj", "out_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = WhisperJsonlDataset(train_items, processor)
    val_dataset = WhisperJsonlDataset(val_items, processor)
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    def compute_metrics(pred) -> dict[str, float]:
        pred_ids = pred.predictions
        label_ids = np.array(pred.label_ids, copy=True)
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        pairs = [
            (normalize_text(ref), normalize_text(hyp))
            for ref, hyp in zip(label_str, pred_str)
            if normalize_text(ref)
        ]
        if not pairs:
            return {"wer": 0.0}
        wer = jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs]) * 100.0
        return {"wer": round(wer, 3)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(checkpoints_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        fp16=use_gpu,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        save_total_limit=2,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0,
        report_to="none",
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    )

    print("Starte Training ...")
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output_dir))
    processor.save_pretrained(str(output_dir))
    print(f"LoRA-Adapter gespeichert: {output_dir}")


if __name__ == "__main__":
    main()
