#!/usr/bin/env python3
"""Seed pluribus.db from a semantic.db snapshot. WAL from the first connection."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db as P  # noqa: E402


def copy_vectors(src, dst, item_ids):
    # Prefer vec0 on both; fall back to linear blobs.
    src.enable_load_extension(True)
    try:
        src.load_extension(P.EXT_PATH)
        rows = src.execute("SELECT rowid, embedding FROM item_vecs").fetchall()
        kind = "vec0"
    except Exception:
        try:
            rows = src.execute("SELECT rowid_, embedding FROM item_vecs_linear").fetchall()
            kind = "linear"
        except Exception as e:
            raise SystemExit(f"source has no vectors: {e}")
    n = 0
    for r in rows:
        rid = r[0]
        if rid not in item_ids:
            continue
        blob = r[1]
        vec = np.frombuffer(blob, dtype=np.float32)
        if vec.size != P.DIM:
            raise SystemExit(f"vector dim {vec.size} for item {rid}")
        P.set_vector(dst, rid, vec)
        n += 1
    return n, kind


def seed(source_db: str, clients_path: str):
    if os.path.exists(P.DB_PATH):
        raise SystemExit(f"refusing to overwrite existing {P.DB_PATH}")
    src = sqlite3.connect(f"file:{source_db}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    items = src.execute("SELECT * FROM items").fetchall()
    ents = src.execute("SELECT * FROM entities").fetchall()
    edges = src.execute("SELECT * FROM edges").fetchall()
    name_by_id = {r["id"]: r["name"] for r in ents}
    item_ids = {r["id"] for r in items}

    with P.session() as dst:
        ts = P.now_iso()
        for r in items:
            dst.execute(
                "INSERT INTO items(id, kind, title, body, tags, source, wiki, created_at, updated_at, "
                "version, created_by, updated_by) VALUES(?,?,?,?,?,?,?,?,?,1,'seed','seed')",
                (r["id"], r["kind"], r["title"], r["body"], r["tags"], r["source"],
                 r["wiki"] if "wiki" in r.keys() else "", r["updated_at"] or ts, r["updated_at"] or ts),
            )
        for r in ents:
            dst.execute(
                "INSERT INTO entities(id, name, kind, item_id) VALUES(?,?,?,?)",
                (r["id"], r["name"], r["kind"], r["item_id"]),
            )
        edge_n = 0
        skipped = 0
        for r in edges:
            src_n = name_by_id.get(r["src"])
            dst_n = name_by_id.get(r["dst"])
            if not src_n or not dst_n:
                skipped += 1
                continue
            dst.execute(
                "INSERT OR IGNORE INTO edges(src, rel, dst, note, created_at, updated_at, version, "
                "created_by, updated_by) VALUES(?,?,?,?,?,?,1,'seed','seed')",
                (src_n, r["rel"], dst_n, r["note"] or "", ts, ts),
            )
            edge_n += 1
        vec_n, vec_kind = copy_vectors(src, dst, item_ids)
        plan = json.loads(Path(clients_path).read_text())
        prefix = plan.get("vault_prefix") or "pluribus_key_"
        for role in ("write", "read"):
            for cid in plan.get(role) or []:
                dst.execute(
                    "INSERT INTO clients(client_id, vault_entry_name, role) VALUES(?,?,?)",
                    (cid, f"{prefix}{cid}", role),
                )
        dst.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)", (str(P.SCHEMA_VERSION),))
        dst.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('embed_model', ?)", (P.EMBED_MODEL,))
        dst.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('embed_dim', ?)", (str(P.DIM),))
        dst.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('seeded_from', ?)", (source_db,))
        dst.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('seeded_at', ?)", (ts,))
        P.log_event(
            dst, actor="seed", role="write", op="seed", object_type="item",
            object_id=None, title="pluribus seed", version_after=1,
            patch={"items": len(items), "entities": len(ents), "edges": edge_n,
                   "vectors": vec_n, "vec_kind": vec_kind, "skipped_edges": skipped,
                   "source": source_db},
        )
        dst.commit()
        got = P.counts(dst, include_tombstones=True)
        fk = dst.execute("PRAGMA foreign_key_check").fetchall()
        integrity = dst.execute("PRAGMA integrity_check").fetchone()[0]
        journal = dst.execute("PRAGMA journal_mode").fetchone()[0]

    src.close()
    report = {
        "source": source_db,
        "dest": P.DB_PATH,
        "source_counts": {"items": len(items), "entities": len(ents), "edges": len(edges)},
        "seeded": got,
        "vectors_copied": vec_n,
        "vec_kind": vec_kind,
        "skipped_edges": skipped,
        "integrity": integrity,
        "foreign_key_check": len(fk),
        "journal": journal,
    }
    print(json.dumps(report, indent=2))
    if integrity != "ok" or fk:
        raise SystemExit("seed integrity failed")
    if got["items"] != len(items) or got["entities"] != len(ents) or got["vectors"] != vec_n:
        raise SystemExit("seed count mismatch")
    if got["edges"] != edge_n - skipped and got["edges"] != len(edges) - skipped:
        # edge_n counted attempts; UNIQUE may have dropped dups
        if got["edges"] < len(edges) - skipped:
            raise SystemExit(f"seed edge mismatch got={got['edges']} src={len(edges)} skipped={skipped}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="semantic.db snapshot path")
    ap.add_argument("--clients", default=str(Path(__file__).with_name("clients.json")))
    args = ap.parse_args()
    seed(args.source, args.clients)


if __name__ == "__main__":
    main()
