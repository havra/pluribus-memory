# Pluribus

A small shared-memory service for a fleet of AI agents. Agents can search,
read, and (if allowed) write items, entities, and edges. The store is SQLite
plus vector search (sqlite-vec, MiniLM-L6-v2 embeddings, dimension 384).

This is a **sanitized snapshot** of the Pluribus service that runs in Ricardo
Havranek's home lab. The live database, client key file, allowlists, and
issued tokens are not in this repository.

## Built with Grok / Grok Bot

Grok Bot helped design Pluribus as the shared memory layer for the lab's
on-prem agents (and for Grok Bot itself): the HTTP API, key roles, backup
unit, and the rule that a new agent only gets a key out of band. The
nightly cloud session review that writes into Pluribus stays private; this
repo is the generic service.

## Layout

- `server.py` / `db.py` / `authz.py` / `seed.py` — service
- `run.sh` — example launcher
- `pluribus.service`, `pluribus-backup.service`, `pluribus-backup.timer`
- `clients.example.json` — copy to a gitignored `clients.json` and put real tokens there
- `backup.sh` — example DB backup

## Quick start

```bash
cp clients.example.json clients.json
# put real tokens only in the local file
python3 server.py
# default listen address is the one in the unit / run.sh (example: 10.0.0.20:8692)
curl -H "Authorization: Bearer <reader-token>" http://127.0.0.1:8692/v1/stats
```

Reload keys with SIGHUP (no process restart required). Restrict who can reach
the port (host firewall or nftables). Do not commit `clients.json` or the
SQLite files.

The server also refuses to store payloads that look like private keys; keep
secrets in a vault, not in memory items.

## License

MIT. See `LICENSE`.
