#!/usr/bin/env bash
# Jalankan Archozy dengan cara paling sederhana.
#   ./run.sh              -> mode normal (memakai model lokal yang sudah diunduh)
#   ./run.sh --demo        -> mode demo (tanpa model, naskah contoh)
#   PORT=8080 ./run.sh     -> ganti port
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8000}"
PY="${PYTHON:-python3}"

if [ -d .venv ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

if [ "${1:-}" = "--demo" ]; then
  export ARCHOZY_DEMO=1
  echo "▸ Mode DEMO (tanpa model ASR)"
fi

if ! "$PY" -c "import fastapi, uvicorn" 2>/dev/null; then
  echo "! Dependensi belum terpasang. Jalankan:"
  echo "    $PY -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

if ! "$PY" -c "import faster_whisper" 2>/dev/null; then
  echo "! faster-whisper belum ada — app akan jalan dalam mode demo."
  echo "  Pasang: pip install -r requirements.txt && python scripts/prepare_models.py --all"
fi

echo "▸ Archozy di http://localhost:$PORT"
exec "$PY" -m uvicorn server.main:app --host 0.0.0.0 --port "$PORT"
