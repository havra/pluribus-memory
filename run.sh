#!/bin/bash
# Start Pluribus with a clean environment (no inherited parent secrets).
set -euo pipefail
exec /usr/bin/env -i \
  HOME="${HOME:-/root}" \
  LANG="${LANG:-C.UTF-8}" \
  PATH="${PATH:-/root/.hermes/semantic/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin}" \
  PLURIBUS_HOME="${PLURIBUS_HOME:-/root/.hermes/pluribus}" \
  PLURIBUS_DB="${PLURIBUS_DB:-/root/.hermes/pluribus/pluribus.db}" \
  PLURIBUS_CLIENTS="${PLURIBUS_CLIENTS:-/root/.hermes/pluribus/clients.json}" \
  PLURIBUS_HOST="${PLURIBUS_HOST:-10.0.0.20}" \
  PLURIBUS_PORT="${PLURIBUS_PORT:-8692}" \
  PLURIBUS_WRITES="${PLURIBUS_WRITES:-0}" \
  PLURIBUS_VEC0="${PLURIBUS_VEC0:-/root/.hermes/semantic/ext/vec0.so}" \
  PLURIBUS_MODEL_DIR="${PLURIBUS_MODEL_DIR:-/root/.hermes/semantic/models/minilm}" \
  /root/.hermes/semantic/venv/bin/python /root/.hermes/pluribus/server.py
