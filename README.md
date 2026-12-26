# kaerntner-whisper-lora

End-to-end LoRA fine-tuning pipeline for `openai/whisper-large-v3-turbo` on AMD ROCm.
It converts spoken Carinthian dialect (Kärntnerisch) directly into Standard German text.

> Languages: **English** (below) | **[Deutsch](#deutsch)**

---

## English

### Verified Results

| Item | Value |
| --- | --- |
| Hardware | AMD Radeon RX 6700 XT (12 GB VRAM), ROCm 6.4, `fp16` |
| Dataset | 270 training clips, 30 unseen validation clips |
| Trainable weights | 6.55 M of 815.43 M (0.80%, LoRA `r=16`) |
| Training time | 26 minutes (5 epochs) |
| Normalized WER | **39.4% → 24.7%** (-14.7 pp) |
| Exact WER | **44.4% → 26.1%** (-18.3 pp) |

Real before/after examples on unseen validation clips:
- *„Armfosten“* → **„einfachsten“**
- *„Verlierungsbefehl“* → **„Linux-Befehl“**
- *„Wegkaffee“* → **„Wecker“**

### What It Includes

- **Recorder** (`src/record.py`): Records 16 kHz mono WAV via PipeWire with 300 balanced German prompts (`prompts.jsonl`).
- **Trainer** (`src/train.py`): Fine-tunes `whisper-large-v3-turbo` with PEFT LoRA on AMD ROCm (`HSA_OVERRIDE_GFX_VERSION=10.3.0`).
- **Evaluator** (`src/eval.py`): Compares base Whisper and LoRA on the exact held-out split (`models/split.json`).
- **Multi-format export** (`src/export.py`): Exports `faster-whisper` (CTranslate2) and `whisper.cpp` (GGML).
- **Native Hex GGUF exporter** (`src/export_hex.py`): Merges LoRA layers, checks tensor orientation via cosine similarity, quantizes to `Q8_0`, and writes a GGUF v3 model for Hex (`transcribe.cpp`).
- **GPU server with capture** (`src/server.py`): Zero-dependency HTTP server (`POST /transcribe`, OpenAI-compatible `POST /v1/audio/transcriptions`). Auto-binds to the Tailscale IP and saves audio to `data/inbox/` for active learning.
- **Laptop client** (`client/laptop_dictate.py`): Standalone Python stdlib dictation client with hotkey toggle (`--toggle`) and clipboard paste (`--paste`).
- **Review tool** (`src/review.py`): Verifies or corrects captured dictations before adding them to `data/metadata.jsonl`.

### Privacy

Personal recordings (`data/`) and trained weights (`models/`) stay local.
`.gitignore` excludes both directories from Git.

### Requirements

- Linux with PipeWire (`pw-record`, `pw-play`) or `ffmpeg`
- Python 3.12 and `uv`
- AMD GPU with ROCm 6.4 (tested on RX 6700 XT, `gfx1031`) or CPU fallback

### Quickstart

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Record voice samples in Carinthian dialect (target text stays Standard German):
   ```bash
   ./run.sh record
   ./run.sh stats
   ```
3. Train the LoRA adapter (minimum 50 clips; 150 to 300 recommended):
   ```bash
   ./run.sh train
   ```
4. Compare base model vs. LoRA on unseen clips:
   ```bash
   ./run.sh eval
   ./run.sh test
   ```
5. Export the model:
   ```bash
   ./run.sh export
   ./run.sh export-hex --import-hex
   ```
6. Start the PC server (binds to Tailscale IP on port `8765` by default):
   ```bash
   ./run.sh server
   ```
7. Use the standalone laptop client (Python 3 stdlib only):
   ```bash
   WHISPER_SERVER_URL=http://<server-ip>:8765 python3 client/laptop_dictate.py
   WHISPER_SERVER_URL=http://<server-ip>:8765 python3 client/laptop_dictate.py --toggle --paste
   ```
8. Review captured dictations for Version 2 training:
   ```bash
   ./run.sh review
   ./run.sh train
   ```

### Third-Party Notices

- `tools/convert-h5-to-ggml.py`: From [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT License).
- `tools/whisper/assets/mel_filters.npz`: From [openai/whisper](https://github.com/openai/whisper) (MIT License).

### License

MIT License. See [LICENSE](LICENSE).

---

## Deutsch

End-to-End LoRA-Feinabstimmung für `openai/whisper-large-v3-turbo` auf AMD ROCm.
Sie wandelt gesprochenes Kärntnerisch direkt in geschriebenes Hochdeutsch um.

### Geprüfte Ergebnisse

| Punkt | Wert |
| --- | --- |
| Hardware | AMD Radeon RX 6700 XT (12 GB VRAM), ROCm 6.4, `fp16` |
| Datensatz | 270 Trainingsaufnahmen, 30 unbekannte Prüfsätze |
| Trainierte Gewichte | 6,55 Mio. von 815,43 Mio. (0,80 %, LoRA `r=16`) |
| Trainingsdauer | 26 Minuten (5 Epochen) |
| Normalisierte WER | **39,4 % → 24,7 %** (-14,7 Prozentpunkte) |
| Exakte WER | **44,4 % → 26,1 %** (-18,3 Prozentpunkte) |

Echte Beispiele auf unbekannten Prüfsätzen:
- *„Armfosten“* → **„einfachsten“**
- *„Verlierungsbefehl“* → **„Linux-Befehl“**
- *„Wegkaffee“* → **„Wecker“**

### Bestandteile

- **Aufnahme-Tool** (`src/record.py`): Nimmt 16-kHz-Mono-WAV über PipeWire mit 300 ausgewogenen Sätzen (`prompts.jsonl`) auf.
- **Training** (`src/train.py`): Trainiert `whisper-large-v3-turbo` per PEFT-LoRA lokal auf AMD ROCm (`HSA_OVERRIDE_GFX_VERSION=10.3.0`).
- **Auswertung** (`src/eval.py`): Vergleicht Basismodell und LoRA auf demselben Prüfsatz (`models/split.json`).
- **Export** (`src/export.py`): Exportiert `faster-whisper` (CTranslate2) und `whisper.cpp` (GGML).
- **Hex-GGUF-Export** (`src/export_hex.py`): Verschmilzt LoRA-Gewichte, prüft die Tensor-Orientierung, quantisiert auf `Q8_0` und schreibt GGUF v3 für Hex (`transcribe.cpp`).
- **GPU-Server mit Mitschnitt** (`src/server.py`): HTTP-Server ohne Zusatzpakete (`POST /transcribe`, OpenAI-kompatibel `POST /v1/audio/transcriptions`). Bindet an die Tailscale-IP und legt Aufnahmen in `data/inbox/` ab.
- **Laptop-Client** (`client/laptop_dictate.py`): Eigenständiges Python-Skript (nur Standardbibliothek) mit Umschaltmodus (`--toggle`) und Einfügen (`--paste`).
- **Prüfwerkzeug** (`src/review.py`): Prüft oder korrigiert mitgeschnittene Diktate vor der Übernahme in `data/metadata.jsonl`.

### Datenschutz

Eigene Aufnahmen (`data/`) und Modellgewichte (`models/`) bleiben lokal.
`.gitignore` schließt beide Ordner aus Git aus.

### Voraussetzungen

- Linux mit PipeWire (`pw-record`, `pw-play`) oder `ffmpeg`
- Python 3.12 und `uv`
- AMD-GPU mit ROCm 6.4 (getestet auf RX 6700 XT, `gfx1031`) oder CPU

### Schnellstart

1. Abhängigkeiten installieren:
   ```bash
   uv sync
   ```
2. Sätze auf Kärntnerisch aufnehmen (der Zieltext bleibt Hochdeutsch):
   ```bash
   ./run.sh record
   ./run.sh stats
   ```
3. LoRA-Adapter trainieren (mindestens 50 Sätze, empfohlen 150 bis 300):
   ```bash
   ./run.sh train
   ```
4. Basismodell und LoRA vergleichen:
   ```bash
   ./run.sh eval
   ./run.sh test
   ```
5. Modell exportieren:
   ```bash
   ./run.sh export
   ./run.sh export-hex --import-hex
   ```
6. PC-Server starten (Standard: Tailscale-IP, Port `8765`):
   ```bash
   ./run.sh server
   ```
7. Laptop-Client starten (braucht nur Python 3):
   ```bash
   WHISPER_SERVER_URL=http://<server-ip>:8765 python3 client/laptop_dictate.py
   WHISPER_SERVER_URL=http://<server-ip>:8765 python3 client/laptop_dictate.py --toggle --paste
   ```
8. Mitschnitte für Version 2 prüfen und neu trainieren:
   ```bash
   ./run.sh review
   ./run.sh train
   ```

### Fremdkomponenten

- `tools/convert-h5-to-ggml.py`: Aus [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT-Lizenz).
- `tools/whisper/assets/mel_filters.npz`: Aus [openai/whisper](https://github.com/openai/whisper) (MIT-Lizenz).

### Lizenz

MIT-Lizenz. Siehe [LICENSE](LICENSE).
