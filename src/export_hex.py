#!/usr/bin/env python3
"""Exportiert Whisper + LoRA als natives Q8_0 GGUF v3 Modell für Hex (transcribe.cpp)."""

from __future__ import annotations

import argparse
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration

DEFAULT_BASE = "openai/whisper-large-v3-turbo"
DEFAULT_ADAPTER = "models/lora-adapter"
DEFAULT_TEMPLATE = str(Path.home() / ".local/share/hex/models/whisper-large-v3-turbo-Q8_0.gguf")
DEFAULT_OUTPUT = "models/hex/kaerntner-whisper-large-v3-turbo-Q8_0.gguf"
DEFAULT_NAME = "Whisper Large v3 Turbo (Kärntnerisch v1)"
HEX_BIN = str(Path.home() / ".local/bin/hex")

GGUF_SCALAR_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


def align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def read_gguf_str(fh) -> str:
    raw_len = fh.read(8)
    if len(raw_len) != 8:
        raise ValueError("Unerwartetes Dateiende beim Lesen der GGUF-Stringlänge.")
    n = struct.unpack("<Q", raw_len)[0]
    data = fh.read(n)
    if len(data) != n:
        raise ValueError("Unerwartetes Dateiende beim Lesen eines GGUF-Strings.")
    return data.decode("utf-8", errors="replace")


def pack_gguf_str(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def skip_gguf_val(fh, val_type: int) -> None:
    if val_type == 8:
        raw_len = fh.read(8)
        n = struct.unpack("<Q", raw_len)[0]
        fh.seek(n, 1)
    elif val_type == 9:
        et, cnt = struct.unpack("<IQ", fh.read(12))
        if et == 8:
            for _ in range(cnt):
                n = struct.unpack("<Q", fh.read(8))[0]
                fh.seek(n, 1)
        elif et in GGUF_SCALAR_SIZES:
            fh.seek(GGUF_SCALAR_SIZES[et] * cnt, 1)
        else:
            raise ValueError(f"Unbekannter GGUF Array-Elementtyp: {et}")
    elif val_type in GGUF_SCALAR_SIZES:
        fh.seek(GGUF_SCALAR_SIZES[val_type], 1)
    else:
        raise ValueError(f"Unbekannter GGUF Werttyp: {val_type}")


def tensor_nbytes(dims: tuple[int, ...], ttype: int) -> int:
    numel = math.prod(dims)
    if ttype == 0:  # F32
        return numel * 4
    if ttype == 8:  # Q8_0 (32 Werte pro 34-Byte-Block)
        if numel % 32 != 0:
            raise ValueError(f"Q8_0 Tensor hat keine durch 32 teilbare Größe: {dims}")
        return (numel // 32) * 34
    raise ValueError(f"Nicht unterstützter GGUF Tensortyp: {ttype}")


def dequantize_q8_0(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
    qs = blocks[:, 2:].copy().view(np.int8).astype(np.float32)
    return (qs * d[:, None]).reshape(shape)


def quantize_q8_0(arr: np.ndarray) -> bytes:
    w = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(w), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.rint(w * inv_d[:, None]), -127, 127).astype(np.int8)
    out = np.empty((w.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 0.0
    return float(np.dot(af, bf) / denom)


def build_lora_tensor_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for i in range(32):
        for short, hf_name in (
            ("q", "q_proj"),
            ("k", "k_proj"),
            ("v", "v_proj"),
            ("out", "out_proj"),
        ):
            mapping[f"enc.blocks.{i}.attn.{short}.weight"] = (
                f"model.encoder.layers.{i}.self_attn.{hf_name}.weight"
            )
    for i in range(4):
        for short, hf_name in (
            ("q", "q_proj"),
            ("k", "k_proj"),
            ("v", "v_proj"),
            ("out", "out_proj"),
        ):
            mapping[f"dec.blocks.{i}.self_attn.{short}.weight"] = (
                f"model.decoder.layers.{i}.self_attn.{hf_name}.weight"
            )
            mapping[f"dec.blocks.{i}.cross_attn.{short}.weight"] = (
                f"model.decoder.layers.{i}.encoder_attn.{hf_name}.weight"
            )
    return mapping


def parse_template_gguf(template_path: Path) -> tuple[int, list[bytes], list[dict], int, int]:
    """Liest GGUF v3 Header, rohe KV-Blöcke und Tensor-Deskriptoren."""
    kv_entries: list[bytes] = []
    alignment = 32
    tensors: list[dict] = []

    with template_path.open("rb") as fh:
        header = fh.read(24)
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", header)
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"Template ist kein GGUF v3: magic={magic!r}, version={version}")

        for _ in range(n_kv):
            start = fh.tell()
            key = read_gguf_str(fh)
            val_type = struct.unpack("<I", fh.read(4))[0]
            if key == "general.alignment" and val_type == 4:
                alignment = struct.unpack("<I", fh.read(4))[0]
            else:
                skip_gguf_val(fh, val_type)
            end = fh.tell()
            fh.seek(start)
            raw_kv = fh.read(end - start)
            kv_entries.append((key, raw_kv))

        for _ in range(n_tensors):
            name = read_gguf_str(fh)
            nd = struct.unpack("<I", fh.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", fh.read(8 * nd))
            ttype, rel_offset = struct.unpack("<IQ", fh.read(12))
            tensors.append(
                {
                    "name": name,
                    "dims": dims,
                    "ttype": ttype,
                    "rel_offset": rel_offset,
                    "nbytes": tensor_nbytes(dims, ttype),
                }
            )

        data_start = align_up(fh.tell(), alignment)

    return version, kv_entries, tensors, data_start, alignment


def export_hex_gguf(
    base_model_name: str,
    adapter_dir: Path,
    template_path: Path,
    output_path: Path,
    model_name: str,
) -> None:
    if not template_path.exists():
        sys.exit(f"FEHLER: Hex-Template fehlt: {template_path}")
    if not adapter_dir.exists():
        sys.exit(f"FEHLER: LoRA-Adapter fehlt: {adapter_dir}. Zuerst ./run.sh train ausführen.")

    print(f"1/4 Lese Hex-Template: {template_path}")
    version, kv_entries, tensors, data_start, alignment = parse_template_gguf(template_path)
    tensor_map = build_lora_tensor_map()
    by_name = {t["name"]: t for t in tensors}

    missing = [name for name in tensor_map if name not in by_name]
    if missing:
        sys.exit(f"FEHLER: Erwartete Tensoren fehlen im Template: {missing[:5]}")

    print(f"    GGUF v{version} | {len(kv_entries)} Metadaten | {len(tensors)} Tensoren | {len(tensor_map)} zu ersetzen")

    print(f"2/4 Lade Basismodell auf CPU (fp32): {base_model_name}")
    base_model = WhisperForConditionalGeneration.from_pretrained(
        base_model_name, dtype=torch.float32
    )

    # Orientierung zwingend vor dem Schreiben prüfen
    probe_gguf_name = "enc.blocks.0.attn.q.weight"
    probe_meta = by_name[probe_gguf_name]
    if probe_meta["ttype"] != 8:
        sys.exit(f"FEHLER: Unerwarteter Typ für {probe_gguf_name}: {probe_meta['ttype']}")
    with template_path.open("rb") as fh:
        fh.seek(data_start + probe_meta["rel_offset"])
        probe_raw = fh.read(probe_meta["nbytes"])
    probe_shape = tuple(reversed(probe_meta["dims"]))
    probe_deq = dequantize_q8_0(probe_raw, probe_shape)
    base_w = base_model.model.encoder.layers[0].self_attn.q_proj.weight.detach().numpy()
    cos_same = cosine_similarity(probe_deq, base_w)
    cos_trans = cosine_similarity(probe_deq, base_w.T)
    if not (cos_same > 0.999 and cos_same > cos_trans + 0.5):
        sys.exit(
            f"FEHLER: Tensor-Orientierung nicht eindeutig! cos={cos_same:.6f}, cos_T={cos_trans:.6f}"
        )
    print(f"    Orientierung geprüft: cos={cos_same:.6f} (transponiert: {cos_trans:.6f})")

    print(f"3/4 Verschmelze LoRA-Adapter: {adapter_dir}")
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    state_dict = merged.state_dict()

    # general.name aktualisieren, alle anderen KVs exakt beibehalten
    new_kv_bytes: list[bytes] = []
    found_name = False
    for key, raw_kv in kv_entries:
        if key == "general.name":
            new_kv_bytes.append(pack_gguf_str("general.name") + struct.pack("<I", 8) + pack_gguf_str(model_name))
            found_name = True
        else:
            new_kv_bytes.append(raw_kv)
    if not found_name:
        new_kv_bytes.append(pack_gguf_str("general.name") + struct.pack("<I", 8) + pack_gguf_str(model_name))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".gguf.tmp")

    # Neue Offsets berechnen (sauber auf alignment ausgerichtet)
    out_offsets: list[int] = []
    cursor = 0
    for t in tensors:
        cursor = align_up(cursor, alignment)
        out_offsets.append(cursor)
        cursor += t["nbytes"]

    print(f"4/4 Quantisiere {len(tensor_map)} Layer (Q8_0) und schreibe {output_path}")
    replaced = 0
    with template_path.open("rb") as src, tmp_path.open("wb") as dst:
        dst.write(struct.pack("<4sIQQ", b"GGUF", version, len(tensors), len(new_kv_bytes)))
        for raw_kv in new_kv_bytes:
            dst.write(raw_kv)
        for t, new_off in zip(tensors, out_offsets):
            dst.write(pack_gguf_str(t["name"]))
            dst.write(struct.pack("<I", len(t["dims"])))
            dst.write(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
            dst.write(struct.pack("<IQ", t["ttype"], new_off))

        header_end = dst.tell()
        out_data_start = align_up(header_end, alignment)
        if out_data_start > header_end:
            dst.write(b"\x00" * (out_data_start - header_end))

        for t, new_off in zip(tensors, out_offsets):
            expected_pos = out_data_start + new_off
            cur_pos = dst.tell()
            if expected_pos > cur_pos:
                dst.write(b"\x00" * (expected_pos - cur_pos))

            gguf_name = t["name"]
            if gguf_name in tensor_map:
                hf_key = tensor_map[gguf_name]
                if hf_key not in state_dict:
                    sys.exit(f"FEHLER: HF-Tensor fehlt: {hf_key}")
                arr = state_dict[hf_key].detach().cpu().numpy()
                if tuple(reversed(arr.shape)) != t["dims"]:
                    sys.exit(
                        f"FEHLER: Formabweichung bei {gguf_name}: HF={arr.shape}, GGUF={t['dims']}"
                    )
                if t["ttype"] != 8:
                    sys.exit(f"FEHLER: {gguf_name} ist nicht Q8_0 (ttype={t['ttype']})")
                qbytes = quantize_q8_0(arr)
                if len(qbytes) != t["nbytes"]:
                    sys.exit(
                        f"FEHLER: Bytegröße bei {gguf_name}: {len(qbytes)} != {t['nbytes']}"
                    )
                dst.write(qbytes)
                replaced += 1
            else:
                src.seek(data_start + t["rel_offset"])
                remaining = t["nbytes"]
                while remaining > 0:
                    chunk = src.read(min(remaining, 4 * 1024 * 1024))
                    if not chunk:
                        sys.exit(f"FEHLER: Template abgeschnitten bei Tensor {gguf_name}")
                    dst.write(chunk)
                    remaining -= len(chunk)

    tmp_path.replace(output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Fertig: {replaced} Layer ersetzt | {size_mb:.1f} MB | {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exportiert Whisper + LoRA als Hex GGUF (Q8_0)")
    parser.add_argument("--base-model", default=DEFAULT_BASE, help="Basismodell")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER, help="Pfad zum LoRA-Adapter")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE, help="Hex Basis-GGUF Template")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Zielpfad für GGUF")
    parser.add_argument("--name", default=DEFAULT_NAME, help="Anzeigename im Modell")
    parser.add_argument("--import-hex", action="store_true", help="Direkt in Hex importieren")
    args = parser.parse_args()

    out_path = Path(args.output)
    export_hex_gguf(args.base_model, Path(args.adapter), Path(args.template), out_path, args.name)

    if args.import_hex:
        hex_cmd = HEX_BIN if Path(HEX_BIN).exists() else shutil.which("hex")
        if not hex_cmd:
            sys.exit("FEHLER: hex Binary nicht gefunden.")
        print(f"Importiere in Hex: {out_path}")
        res = subprocess.run(
            [hex_cmd, "model", "import", str(out_path.resolve()), "--name", args.name],
            check=True,
            text=True,
            capture_output=True,
        )
        print(res.stdout.strip())


if __name__ == "__main__":
    main()
