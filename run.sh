#!/bin/bash
# Start Pluribus with a clean environment (no inherited parent secrets).
set -euo pipefail
exec /usr/bin/env -i \
  HOME="${HOME:-/opt/pluribus}" \
  LANG="${LANG:-C.UTF-8}" \
  PATH="${PATH:-/opt/pluribus/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin}" \
  PLURIBUS_HOME="${PLURIBUS_HOME:-/opt/pluribus}" \
  PLURIBUS_DB="${PLURIBUS_DB:-/opt/pluribus/pluribus.db}" \
  PLURIBUS_CLIENTS="${PLURIBUS_CLIENTS:-/opt/pluribus/clients.json}" \
  PLURIBUS_HOST="${PLURIBUS_HOST:-10.0.0.20}" \
  PLURIBUS_PORT="${PLURIBUS_PORT:-8692}" \
  PLURIBUS_WRITES="${PLURIBUS_WRITES:-0}" \
  PLURIBUS_VEC0="${PLURIBUS_VEC0:-/opt/pluribus/ext/vec0.so}" \
  PLURIBUS_MODEL_DIR="${PLURIBUS_MODEL_DIR:-/opt/pluribus/models/minilm}" \
  python3 /opt/pluribus/server.py
