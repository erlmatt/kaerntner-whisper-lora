#!/usr/bin/env bash
set -euo pipefail

export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

usage() {
    cat <<'EOF'
Verwendung: ./run.sh <befehl> [optionen]

Befehle:
  record      Sätze auf Kärntnerisch aufnehmen
  stats       Aufnahmestand anzeigen
  train       LoRA-Adapter auf der GPU trainieren
  eval        Basismodell und LoRA-Adapter vergleichen
  export      Für faster-whisper und whisper.cpp exportieren
  export-hex  Natives Q8_0 GGUF für Hex bauen
  server      Tailscale-Whisper-Server mit Mitschnitt starten
  review      Mitgeschnittene Diktate für Training prüfen
  test        Live-Test mit Mikrofon starten
EOF
}

if [[ $# -lt 1 ]]; then
    usage
    exit 1
fi

CMD="$1"
shift

case "$CMD" in
    record)
        exec uv run python src/record.py "$@"
        ;;
    stats)
        exec uv run python src/record.py --stats "$@"
        ;;
    train)
        exec uv run python src/train.py "$@"
        ;;
    eval)
        exec uv run python src/eval.py "$@"
        ;;
    export)
        exec uv run python src/export.py "$@"
        ;;
    export-hex)
        exec uv run python src/export_hex.py "$@"
        ;;
    server)
        exec uv run python src/server.py "$@"
        ;;
    review)
        exec uv run python src/review.py "$@"
        ;;
    test)
        exec uv run python src/test_mic.py "$@"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "FEHLER: Unbekannter Befehl: $CMD" >&2
        usage
        exit 1
        ;;
esac
