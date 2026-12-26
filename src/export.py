#!/usr/bin/env python3
"""Verschmilzt den LoRA-Adapter mit Whisper und exportiert für faster-whisper und whisper.cpp."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

DEFAULT_BASE = "openai/whisper-large-v3-turbo"
DEFAULT_ADAPTER = "models/lora-adapter"
DEFAULT_MERGED = "models/merged-hf"
DEFAULT_FASTER = "models/faster-whisper"
DEFAULT_CPP = "models/whisper-cpp"
CPP_OUTPUT_NAME = "ggml-kaerntner-whisper-large-v3-turbo.bin"
CONVERTER_SCRIPT = Path("tools/convert-h5-to-ggml.py")
TOOLS_DIR = Path("tools")


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def merge_adapter(base_model_name: str, adapter_dir: Path, merged_dir: Path) -> None:
    print(f"1/3 Verschmelze Adapter auf CPU (fp32): {adapter_dir} -> {merged_dir}")
    processor = WhisperProcessor.from_pretrained(base_model_name, language="German", task="transcribe")
    base_model = WhisperForConditionalGeneration.from_pretrained(
        base_model_name, torch_dtype=torch.float32
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()

    merged_model.config.use_cache = True
    merged_model.config.apply_spec_augment = False
    merged_model.generation_config.language = "german"
    merged_model.generation_config.task = "transcribe"
    merged_model.generation_config.forced_decoder_ids = None

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
    merged_model.generation_config.save_pretrained(str(merged_dir))
    processor.save_pretrained(str(merged_dir))

    # Prüfe Dateien, die tools/convert-h5-to-ggml.py benötigt
    for req in ("config.json", "vocab.json", "added_tokens.json"):
        req_path = merged_dir / req
        if not req_path.exists():
            sys.exit(f"FEHLER: Erwartete Datei fehlt nach Merge: {req_path}")
    print("Merge abgeschlossen.")


def export_faster_whisper(merged_dir: Path, faster_dir: Path, quantization: str) -> None:
    print(f"\n2/3 Exportiere faster-whisper ({quantization}): {faster_dir}")
    converter = shutil.which("ct2-transformers-converter")
    if not converter:
        sys.exit("FEHLER: ct2-transformers-converter nicht gefunden.")

    faster_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        converter,
        "--model",
        str(merged_dir),
        "--output_dir",
        str(faster_dir),
        "--copy_files",
        "tokenizer.json",
        "preprocessor_config.json",
        "--quantization",
        quantization,
        "--force",
    ]
    subprocess.run(cmd, check=True)

    print("Prüfe faster-whisper Modell ...")
    from faster_whisper import WhisperModel

    _ = WhisperModel(str(faster_dir), device="cpu", compute_type="int8")
    total_mb = sum(p.stat().st_size for p in faster_dir.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"faster-whisper exportiert ({total_mb:.1f} MB): {faster_dir}")


def export_whisper_cpp(merged_dir: Path, cpp_dir: Path) -> None:
    print(f"\n3/3 Exportiere whisper.cpp (GGML f16): {cpp_dir}")
    if not CONVERTER_SCRIPT.exists():
        sys.exit(f"FEHLER: Converter fehlt: {CONVERTER_SCRIPT}")
    mel_file = TOOLS_DIR / "whisper" / "assets" / "mel_filters.npz"
    if not mel_file.exists():
        sys.exit(f"FEHLER: Mel-Filter fehlen: {mel_file}")

    cpp_dir.mkdir(parents=True, exist_ok=True)
    raw_out = cpp_dir / "ggml-model.bin"
    if raw_out.exists():
        raw_out.unlink()

    cmd = [
        sys.executable,
        str(CONVERTER_SCRIPT),
        str(merged_dir),
        str(TOOLS_DIR),
        str(cpp_dir),
    ]
    subprocess.run(cmd, check=True)

    if not raw_out.exists():
        sys.exit(f"FEHLER: Converter hat {raw_out} nicht erzeugt.")

    final_out = cpp_dir / CPP_OUTPUT_NAME
    if final_out.exists():
        final_out.unlink()
    raw_out.rename(final_out)
    print(f"whisper.cpp exportiert ({file_size_mb(final_out):.1f} MB): {final_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exportiert Whisper + LoRA für faster-whisper und whisper.cpp")
    parser.add_argument("--base-model", default=DEFAULT_BASE, help="Basismodell")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Pfad zum LoRA-Adapter")
    parser.add_argument("--merged-dir", default=DEFAULT_MERGED, help="Zwischenordner für verschmolzenes HF-Modell")
    parser.add_argument("--faster-dir", default=DEFAULT_FASTER, help="Zielordner faster-whisper")
    parser.add_argument("--cpp-dir", default=DEFAULT_CPP, help="Zielordner whisper.cpp")
    parser.add_argument(
        "--quantization",
        default="float16",
        choices=["float16", "int8_float16", "int8", "float32"],
        help="Quantisierung für faster-whisper",
    )
    parser.add_argument("--skip-faster", action="store_true", help="faster-whisper überspringen")
    parser.add_argument("--skip-cpp", action="store_true", help="whisper.cpp überspringen")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter)
    if not adapter_dir.exists():
        sys.exit(f"FEHLER: LoRA-Adapter fehlt: {adapter_dir}. Zuerst ./run.sh train ausführen.")

    merged_dir = Path(args.merged_dir)
    merge_adapter(args.base_model, adapter_dir, merged_dir)

    if not args.skip_faster:
        export_faster_whisper(merged_dir, Path(args.faster_dir), args.quantization)
    if not args.skip_cpp:
        export_whisper_cpp(merged_dir, Path(args.cpp_dir))

    print("\nExport fertig.")


if __name__ == "__main__":
    main()
