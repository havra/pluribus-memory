#!/bin/bash
# Consistent Pluribus backup: WAL checkpoint, VACUUM INTO, JSONL export, optional NAS copy.
# Never prints secret values (the DB must not contain any).
set -euo pipefail
HOME_DIR="${PLURIBUS_HOME:-/root/.hermes/pluribus}"
DB="${PLURIBUS_DB:-$HOME_DIR/pluribus.db}"
LOCAL="${HOME_DIR}/backups"
KEEP_LOCAL="${PLURIBUS_BACKUP_KEEP_LOCAL:-7}"
NAS_HOST="${PLURIBUS_NAS_HOST:-synology-vault}"
NAS_DIR="${PLURIBUS_NAS_DIR:-/volume1/share/pluribus-backups}"
STAMP="$(date +%Y%m%d-%H%M-PST)"
umask 077
mkdir -p "$LOCAL"
DEST="$LOCAL/pluribus-$STAMP"
mkdir -p "$DEST"

if [ ! -f "$DB" ]; then
  echo "no db at $DB" >&2
  exit 1
fi

# checkpoint then vacuum into a new file (opens without -wal)
/root/.hermes/semantic/venv/bin/python - "$DB" "$DEST/pluribus.db" << 'PY'
import os, sqlite3, sys, json
src, dest = sys.argv[1], sys.argv[2]
con = sqlite3.connect(src, timeout=30)
con.execute("PRAGMA busy_timeout=5000")
con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
# VACUUM INTO needs a new path
con.execute("VACUUM INTO ?", (dest,))
con.close()
os.chmod(dest, 0o600)
# export
dcon = sqlite3.connect(f"file:{dest}?mode=ro", uri=True)
dcon.row_factory = sqlite3.Row
def dump(table):
    path = os.path.join(os.path.dirname(dest), f"{table}.jsonl")
    rows = dcon.execute(f"SELECT * FROM {table}")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(dict(r), default=str) + "\n")
    os.chmod(path, 0o600)
for t in ("items", "entities", "edges", "memory_events", "clients", "meta"):
    dump(t)
print("vacuum_ok", dest)
print("journal", dcon.execute("PRAGMA journal_mode").fetchone()[0])
print("wal_beside", os.path.exists(dest + "-wal"))
dcon.close()
PY

# unit + nft + non-secret config
cp -a /etc/systemd/system/pluribus.service "$DEST/" 2>/dev/null || true
cp -a /etc/systemd/system/pluribus-8692-allowlist.service "$DEST/" 2>/dev/null || true
cp -a "$HOME_DIR/pluribus-8692-allowlist.nft" "$HOME_DIR/clients.json" "$DEST/" 2>/dev/null || true
# first backup (or force) includes a pointer to the shared MiniLM path, not a second 90MiB copy every day
printf '%s\n' "model_dir=/root/.hermes/semantic/models/minilm" > "$DEST/MODEL_PATH.txt"

# prune local dated dirs, keep last N
ls -1d "$LOCAL"/pluribus-*-PST 2>/dev/null | sort | head -n -"$KEEP_LOCAL" | while read -r old; do
  rm -rf "$old"
done

echo "LOCAL_BACKUP=$DEST"

# NAS copy is best-effort; caller may retry
if [ "${PLURIBUS_SKIP_NAS:-0}" != "1" ]; then
  if ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes "$NAS_HOST" \
      "mkdir -p '$NAS_DIR' && chmod 700 '$NAS_DIR'"; then
    # Synology sshd may not offer the scp/sftp subsystem; stream a tar instead.
    leaf=$(basename "$DEST")
    parent=$(dirname "$DEST")
    if tar -C "$parent" -cf - "$leaf" | ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes "$NAS_HOST"         "tar -C '$NAS_DIR' -xf -"; then
      echo "NAS_BACKUP=$NAS_HOST:$NAS_DIR/$leaf"
    else
      echo "NAS_COPY_FAILED" >&2
      exit 3
    fi
  else
    echo "NAS_UNREACHABLE" >&2
    exit 3
  fi
fi
