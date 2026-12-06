"""Load Pluribus bearer keys from clients.json, the environment, or an optional secrets CLI.

Never log key values.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

CLIENTS_PATH = Path(os.environ.get("PLURIBUS_CLIENTS", "/opt/pluribus/clients.json"))

_reload_lock = threading.Lock()
# Per-process random HMAC key so bearer tokens are matched in O(1) without storing
# plaintext keys in the hot lookup table or leaking timing via linear scan.
_PEPPER = os.urandom(32)
# Atomic immutable snapshots swapped on load_keys() — lock-free reads.
_clients: dict[str, dict] = {}
_by_digest: dict[bytes, dict] = {}


def _digest(key: str) -> bytes:
    return hmac.new(_PEPPER, key.encode("utf-8"), hashlib.sha256).digest()


def _load_client_plan():
    data = json.loads(CLIENTS_PATH.read_text())
    plan = []
    for role in ("write", "read"):
        for cid in data.get(role) or []:
            plan.append({"client_id": cid, "role": role})
    return plan, data


def _parse_get_many(stdout: str, expected_names):
    values = {}
    for line in stdout.splitlines():
        if not line or "\t" not in line:
            continue
        name, value = line.split("\t", 1)
        values[name] = value
    missing = [n for n in expected_names if n not in values or not values[n]]
    if missing:
        raise RuntimeError(f"vault missing or empty entries: {', '.join(missing)}")
    return values


def _env_key_name(client_id: str) -> str:
    return "PLURIBUS_KEY_" + client_id.upper().replace("-", "_")


def load_keys():
    """Refresh keys from env, clients.json, or SECRETS_CLI. Values stay in process memory only."""
    plan, data = _load_client_plan()
    file_keys = data.get("keys") or {}
    values = {}
    missing = []
    for p in plan:
        cid = p["client_id"]
        env = os.environ.get(_env_key_name(cid))
        if env:
            values[cid] = env
        elif file_keys.get(cid):
            values[cid] = file_keys[cid]
        else:
            missing.append(cid)

    cli = os.environ.get("SECRETS_CLI")
    if missing and cli:
        proc = subprocess.run(
            [cli, "get-many", *missing],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()[-1:] or ["unknown"]
            raise RuntimeError(f"SECRETS_CLI get-many failed rc={proc.returncode} err={err[0]}")
        extra = _parse_get_many(proc.stdout, missing)
        proc.stdout = ""
        values.update(extra)
        missing = [c for c in missing if c not in values]

    if missing:
        raise RuntimeError("missing keys for clients: " + ", ".join(missing))

    by_id = {}
    by_digest = {}
    for p in plan:
        key = values[p["client_id"]]
        rec = {"client_id": p["client_id"], "role": p["role"]}
        by_id[p["client_id"]] = rec
        by_digest[_digest(key)] = rec
    with _reload_lock:
        global _clients, _by_digest
        _clients = by_id
        _by_digest = by_digest
    print(f"[pluribus] loaded {len(plan)} keys (values not logged)", file=sys.stderr)
    return [p["client_id"] for p in plan]


def client_names():
    snap = _clients
    return {cid: {"role": rec["role"]} for cid, rec in snap.items()}


def authenticate(authorization_header: str | None):
    if not authorization_header or not authorization_header.startswith("Bearer "):
        return None
    offered = authorization_header[7:].strip()
    if not offered:
        return None
    return _by_digest.get(_digest(offered))
