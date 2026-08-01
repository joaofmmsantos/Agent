#!/usr/bin/env bash
# Start the RAG Library. First run creates .venv and installs dependencies.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "Creating virtualenv…"
  python3 -m venv .venv
  ./.venv/bin/pip install --quiet --upgrade pip
  ./.venv/bin/pip install --quiet -r requirements.txt
fi

[ -f .env ] && set -a && . ./.env && set +a || true

HOST="${RAG_HOST:-127.0.0.1}"
PORT="${RAG_PORT:-8000}"
echo "RAG Library → http://${HOST}:${PORT}"
exec ./.venv/bin/uvicorn app.main:app --host "$HOST" --port "$PORT" "$@"
