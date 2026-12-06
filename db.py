"""Pluribus SQLite store: WAL, persistent thread-local connections, MiniLM-384, in-memory vector/graph caches."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import threading
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

HOME = Path(os.environ.get("PLURIBUS_HOME", "/root/.hermes/pluribus"))
DB_PATH = os.environ.get("PLURIBUS_DB", str(HOME / "pluribus.db"))
EXT_PATH = os.environ.get("PLURIBUS_VEC0", "/root/.hermes/semantic/ext/vec0.so")
MODEL_DIR = os.environ.get("PLURIBUS_MODEL_DIR", "/root/.hermes/semantic/models/minilm")
DIM = 384
SCHEMA_VERSION = 1
EMBED_MODEL = "all-MiniLM-L6-v2"
USE_VEC0 = False

_ort = None
_tok_single = None
_tok_batch = None
_in_names: list[str] = []
_embed_lock = threading.Lock()

_init_done = False
_init_lock = threading.Lock()
_write_lock = threading.RLock()
_tls = threading.local()

# In-memory caches invalidated automatically by (_cache_gen, PRAGMA data_version)
_cache_lock = threading.RLock()
_cache_gen = 0
_vec_state: tuple[int, int] = (-1, -1)
_vec_ids: np.ndarray | None = None
_vec_mat: np.ndarray | None = None

_graph_state: tuple[int, int] = (-1, -1)
_graph_adj_live: dict[str, list[tuple[str, str, str, str | None]]] = {}
_graph_adj_all: dict[str, list[tuple[str, str, str, str | None]]] = {}
_graph_kinds: dict[str, str | None] = {}
_graph_item_to_ent: dict[int, str] = {}

SECRET_RE = re.compile(
    r"(?i)("
    r"sk-[A-Za-z0-9]{8,}"
    r"|Bearer\s+[A-Za-z0-9._\-+=/]{16,}"
    r"|-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
    r"|AKIA[0-9A-Z]{16}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"
    r")"
)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def writes_enabled() -> bool:
    return os.environ.get("PLURIBUS_WRITES", "0").strip() in {"1", "true", "TRUE", "yes", "on"}


def looks_like_secret(*parts: str) -> bool:
    blob = "\n".join(p or "" for p in parts)
    return bool(SECRET_RE.search(blob))


def _ensure_embedder():
    global _ort, _tok_single, _tok_batch, _in_names
    if _ort is not None:
        return
    with _embed_lock:
        if _ort is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.log_severity_level = 3
        _ort = ort.InferenceSession(
            os.path.join(MODEL_DIR, "model.onnx"),
            providers=["CPUExecutionProvider"],
            sess_options=sess_options,
        )
        tok_path = os.path.join(MODEL_DIR, "tokenizer.json")
        t_single = Tokenizer.from_file(tok_path)
        t_single.no_padding()
        t_batch = Tokenizer.from_file(tok_path)
        t_batch.enable_padding(length=None)
        _tok_single = t_single
        _tok_batch = t_batch
        _in_names = [i.name for i in _ort.get_inputs()]


def _run_ort(ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    feed = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in _in_names:
        feed["token_type_ids"] = np.zeros_like(ids)
    out = _ort.run(None, feed)[0]
    if out.ndim == 3:
        m = mask[:, :, None].astype(np.float32)
        out = (out * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.clip(norm, 1e-12, None)).astype(np.float32)


@lru_cache(maxsize=512)
def _embed_single_cached(text: str) -> bytes:
    _ensure_embedder()
    enc = _tok_single.encode(text)
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    vec = _run_ort(ids, mask)[0]
    return np.ascontiguousarray(vec, dtype=np.float32).tobytes()


def embed_texts(texts):
    _ensure_embedder()
    if len(texts) == 1:
        raw = _embed_single_cached(texts[0])
        return np.frombuffer(raw, dtype=np.float32).reshape(1, DIM)
    enc = _tok_batch.encode_batch(texts)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    return _run_ort(ids, mask)


SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS items(
  id INTEGER PRIMARY KEY,
  kind TEXT,
  title TEXT UNIQUE NOT NULL,
  body TEXT,
  tags TEXT,
  source TEXT,
  wiki TEXT,
  created_at TEXT,
  updated_at TEXT,
  version INTEGER NOT NULL,
  created_by TEXT,
  updated_by TEXT,
  tombstoned_at TEXT,
  tombstoned_by TEXT
);
CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY,
  name TEXT UNIQUE NOT NULL,
  kind TEXT,
  item_id INTEGER REFERENCES items(id)
);
CREATE TABLE IF NOT EXISTS edges(
  src TEXT NOT NULL,
  rel TEXT NOT NULL,
  dst TEXT NOT NULL,
  note TEXT,
  created_at TEXT,
  updated_at TEXT,
  version INTEGER NOT NULL,
  created_by TEXT,
  updated_by TEXT,
  tombstoned_at TEXT,
  tombstoned_by TEXT,
  PRIMARY KEY (src, rel, dst)
);
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
  title, body, tags, content='items', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
  INSERT INTO items_fts(rowid, title, body, tags)
  VALUES (new.id, new.title, new.body, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
  INSERT INTO items_fts(items_fts, rowid, title, body, tags)
  VALUES('delete', old.id, old.title, old.body, old.tags);
END;
CREATE TRIGGER IF NOT EXISTS items_au AFTER UPDATE ON items BEGIN
  INSERT INTO items_fts(items_fts, rowid, title, body, tags)
  VALUES('delete', old.id, old.title, old.body, old.tags);
  INSERT INTO items_fts(rowid, title, body, tags)
  VALUES (new.id, new.title, new.body, new.tags);
END;
CREATE TABLE IF NOT EXISTS memory_events(
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL,
  actor TEXT NOT NULL,
  role TEXT,
  session_id TEXT,
  request_id TEXT,
  op TEXT NOT NULL,
  object_type TEXT NOT NULL,
  object_id TEXT,
  title TEXT,
  version_before INTEGER,
  version_after INTEGER,
  patch_json TEXT,
  src_ip TEXT
);
CREATE TABLE IF NOT EXISTS clients(
  client_id TEXT PRIMARY KEY,
  vault_entry_name TEXT,
  role TEXT NOT NULL,
  revoked_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_memory_events_title ON memory_events(title, id DESC);
CREATE INDEX IF NOT EXISTS idx_memory_events_object_id ON memory_events(object_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_entities_item_id ON entities(item_id);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
CREATE INDEX IF NOT EXISTS idx_items_tombstoned ON items(tombstoned_at);
"""


def _configure_conn(con: sqlite3.Connection, query_only: bool, load_vec: bool = True):
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=5000")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA cache_size=-32768")
    con.execute("PRAGMA mmap_size=67108864")
    con.execute("PRAGMA temp_store=MEMORY")
    if query_only:
        con.execute("PRAGMA query_only=ON")
    if load_vec:
        con.enable_load_extension(True)
        try:
            con.load_extension(EXT_PATH)
        except Exception:  # noqa: BLE001
            pass


def init_db():
    global _init_done, USE_VEC0
    if _init_done:
        return
    with _init_lock:
        if _init_done:
            return
        Path(DB_PATH).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        con = sqlite3.connect(DB_PATH, timeout=30.0)
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA busy_timeout=5000")
            mode = con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise RuntimeError(f"failed to enable WAL, journal_mode={mode!r}")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA foreign_keys=ON")
            con.execute("PRAGMA wal_autocheckpoint=1000")
            con.enable_load_extension(True)
            try:
                con.load_extension(EXT_PATH)
                con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS item_vecs USING vec0(embedding FLOAT[384])")
                USE_VEC0 = True
            except Exception as e:  # noqa: BLE001
                print(f"[pluribus] vec0 unavailable, using numpy scan ({type(e).__name__})", file=sys.stderr)
                con.execute(
                    "CREATE TABLE IF NOT EXISTS item_vecs_linear("
                    "rowid_ INTEGER PRIMARY KEY, embedding BLOB)"
                )
                USE_VEC0 = False
            con.executescript(SCHEMA)
            con.execute("PRAGMA optimize")
            con.commit()
            _init_done = True
        finally:
            con.close()


def connect(query_only: bool = False):
    """Open a fresh configured connection (kept for external scripts like seed.py)."""
    init_db()
    con = sqlite3.connect(DB_PATH, timeout=30.0)
    _configure_conn(con, query_only=query_only, load_vec=USE_VEC0)
    return con


def _get_tls_conn(query_only: bool) -> sqlite3.Connection:
    attr = "ro_con" if query_only else "rw_con"
    con = getattr(_tls, attr, None)
    if con is None:
        con = sqlite3.connect(DB_PATH, timeout=30.0)
        _configure_conn(con, query_only=query_only, load_vec=USE_VEC0)
        setattr(_tls, attr, con)
    return con


@contextmanager
def session(query_only: bool = False):
    init_db()
    if query_only:
        con = _get_tls_conn(query_only=True)
        yield con
    else:
        with _write_lock:
            con = _get_tls_conn(query_only=False)
            try:
                yield con
            except Exception:
                try:
                    con.rollback()
                except sqlite3.Error:
                    pass
                raise


def _bump_cache():
    global _cache_gen
    with _cache_lock:
        _cache_gen += 1


def _data_version(con: sqlite3.Connection) -> int:
    return int(con.execute("PRAGMA data_version").fetchone()[0])


def _ensure_vec_cache(con: sqlite3.Connection):
    global _vec_state, _vec_ids, _vec_mat
    dv = _data_version(con)
    key = (_cache_gen, dv)
    if _vec_state == key and _vec_ids is not None:
        return _vec_ids, _vec_mat
    with _cache_lock:
        if _vec_state == key and _vec_ids is not None:
            return _vec_ids, _vec_mat
        if USE_VEC0:
            rows = con.execute("SELECT rowid, embedding FROM item_vecs").fetchall()
        else:
            rows = con.execute("SELECT rowid_, embedding FROM item_vecs_linear").fetchall()
        if not rows:
            _vec_ids = np.empty(0, dtype=np.int64)
            _vec_mat = np.empty((0, DIM), dtype=np.float32)
        else:
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            buf = b"".join(bytes(r[1]) for r in rows)
            mat = np.frombuffer(buf, dtype=np.float32).reshape(len(rows), DIM).copy()
            _vec_ids = ids
            _vec_mat = mat
        _vec_state = key
        return _vec_ids, _vec_mat


def _ensure_graph_cache(con: sqlite3.Connection):
    global _graph_state, _graph_adj_live, _graph_adj_all, _graph_kinds, _graph_item_to_ent
    dv = _data_version(con)
    key = (_cache_gen, dv)
    if _graph_state == key:
        return _graph_adj_live, _graph_adj_all, _graph_kinds, _graph_item_to_ent
    with _cache_lock:
        if _graph_state == key:
            return _graph_adj_live, _graph_adj_all, _graph_kinds, _graph_item_to_ent
        adj_live: dict[str, list[tuple[str, str, str, str | None]]] = {}
        adj_all: dict[str, list[tuple[str, str, str, str | None]]] = {}
        for e in con.execute("SELECT src, rel, dst, note, tombstoned_at FROM edges"):
            src, rel, dst, note, tomb = e[0], e[1], e[2], e[3], e[4]
            adj_all.setdefault(src, []).append(("out", rel, dst, note))
            adj_all.setdefault(dst, []).append(("in", rel, src, note))
            if not tomb:
                adj_live.setdefault(src, []).append(("out", rel, dst, note))
                adj_live.setdefault(dst, []).append(("in", rel, src, note))
        kinds: dict[str, str | None] = {}
        item_to_ent: dict[int, str] = {}
        for r in con.execute("SELECT name, kind, item_id FROM entities"):
            kinds[r[0]] = r[1]
            if r[2] is not None:
                item_to_ent[int(r[2])] = r[0]
        _graph_adj_live = adj_live
        _graph_adj_all = adj_all
        _graph_kinds = kinds
        _graph_item_to_ent = item_to_ent
        _graph_state = key
        return _graph_adj_live, _graph_adj_all, _graph_kinds, _graph_item_to_ent


def warmup():
    """Pre-initialize DB, ONNX session, and in-memory caches at startup."""
    init_db()
    _ensure_embedder()
    enc = _tok_single.encode("pluribus warmup")
    _run_ort(np.array([enc.ids], dtype=np.int64), np.array([enc.attention_mask], dtype=np.int64))
    with session(query_only=True) as con:
        _ensure_vec_cache(con)
        _ensure_graph_cache(con)


def set_vector(con, item_id, vec):
    blob = np.ascontiguousarray(vec, dtype=np.float32).tobytes()
    if USE_VEC0:
        con.execute("DELETE FROM item_vecs WHERE rowid = ?", (item_id,))
        con.execute("INSERT INTO item_vecs(rowid, embedding) VALUES(?, ?)", (item_id, blob))
    else:
        con.execute(
            "INSERT OR REPLACE INTO item_vecs_linear(rowid_, embedding) VALUES(?, ?)",
            (item_id, blob),
        )


def knn(con, qvec, k):
    ids, mat = _ensure_vec_cache(con)
    n = len(ids)
    if n == 0:
        return []
    sims = mat @ qvec
    if n > k:
        part = np.argpartition(-sims, k)[:k]
        order = part[np.argsort(-sims[part])]
    else:
        order = np.argsort(-sims)
    top_sims = sims[order]
    dists = np.sqrt(np.clip(2.0 - 2.0 * top_sims, 0.0, 4.0))
    return [(int(ids[i]), float(d)) for i, d in zip(order, dists)]


def meta_get(con, key, default=None):
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def counts(con, include_tombstones=False):
    if include_tombstones:
        row = con.execute(
            "SELECT (SELECT count(*) FROM items) AS items, "
            "(SELECT count(*) FROM entities) AS entities, "
            "(SELECT count(*) FROM edges) AS edges"
        ).fetchone()
    else:
        row = con.execute(
            "SELECT (SELECT count(*) FROM items WHERE tombstoned_at IS NULL) AS items, "
            "(SELECT count(*) FROM entities) AS entities, "
            "(SELECT count(*) FROM edges WHERE tombstoned_at IS NULL) AS edges"
        ).fetchone()
    ids, _ = _ensure_vec_cache(con)
    return {"items": row["items"], "entities": row["entities"], "edges": row["edges"], "vectors": len(ids)}


def log_event(con, *, actor, role, op, object_type, object_id=None, title=None,
              version_before=None, version_after=None, patch=None, session_id=None,
              request_id=None, src_ip=None):
    con.execute(
        "INSERT INTO memory_events(ts, actor, role, session_id, request_id, op, object_type, "
        "object_id, title, version_before, version_after, patch_json, src_ip) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (now_iso(), actor, role, session_id, request_id, op, object_type,
         None if object_id is None else str(object_id), title, version_before, version_after,
         None if patch is None else json.dumps(patch), src_ip),
    )


def get_item(con, id_or_title, include_tombstones=False):
    extra = "" if include_tombstones else " AND tombstoned_at IS NULL"
    row = None
    if str(id_or_title).isdigit():
        row = con.execute("SELECT * FROM items WHERE id = ?" + extra, (int(id_or_title),)).fetchone()
    if row is None:
        row = con.execute("SELECT * FROM items WHERE title = ?" + extra, (id_or_title,)).fetchone()
    return dict(row) if row else None


def _fts_search(con, query: str) -> list[tuple[int, float]]:
    try:
        rows = con.execute(
            "SELECT rowid FROM items_fts WHERE items_fts MATCH ? ORDER BY bm25(items_fts) LIMIT 25",
            (query,),
        ).fetchall()
        return [(r[0], 0.0) for r in rows]
    except sqlite3.OperationalError:
        try:
            rows = con.execute(
                "SELECT rowid FROM items_fts WHERE items_fts MATCH ? ORDER BY bm25(items_fts) LIMIT 25",
                ('"' + query.replace('"', '""') + '"',),
            ).fetchall()
            return [(r[0], 0.0) for r in rows]
        except sqlite3.OperationalError:
            return []


def search(con, query, k=5, mode="hybrid", include_tombstones=False):
    k = max(1, min(int(k), 25))
    if mode == "keyword":
        kw_list = _fts_search(con, query)
        fused = kw_list[: k * 2 if not include_tombstones else k]
    elif mode == "vector":
        qvec = embed_texts([query])[0]
        fused = knn(con, qvec, k if include_tombstones else max(k + 5, k))
    else:
        qvec = embed_texts([query])[0]
        vec_list = knn(con, qvec, max(k * 3, 15))
        kw_list = _fts_search(con, query)
        scores: dict[int, float] = {}
        for lst in (vec_list, kw_list):
            for rank, (item_id, _) in enumerate(lst):
                scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (60.0 + rank + 1.0)
        fused = sorted(scores.items(), key=lambda x: -x[1])[: k * 3]

    if not fused:
        return []

    cand_ids = [item_id for item_id, _ in fused]
    placeholders = ",".join("?" for _ in cand_ids)
    rows = con.execute(f"SELECT * FROM items WHERE id IN ({placeholders})", cand_ids).fetchall()
    by_id = {r["id"]: r for r in rows}

    out = []
    for item_id, score in fused:
        r = by_id.get(item_id)
        if r is None:
            continue
        if (not include_tombstones) and r["tombstoned_at"]:
            continue
        d = dict(r)
        d["score"] = score
        out.append(d)
        if len(out) >= k:
            break
    return out


def neighbors(con, name, depth=2, include_tombstones=False):
    depth = max(0, min(int(depth), 6))
    adj_live, adj_all, kinds, item_to_ent = _ensure_graph_cache(con)
    if name not in kinds:
        item = get_item(con, name, include_tombstones=True)
        if item and item["id"] in item_to_ent:
            name = item_to_ent[item["id"]]
        else:
            return None
    adj = adj_all if include_tombstones else adj_live
    rows = []
    seen = {name}
    frontier = deque([(name, 0)])
    while frontier:
        ent, dep = frontier.popleft()
        if dep > depth:
            continue
        rows.append({"depth": dep, "name": ent, "kind": kinds.get(ent, "?")})
        if dep == depth:
            continue
        for direction, rel, nxt, note in adj.get(ent, ()):
            rows.append({"depth": dep, "dir": direction, "rel": rel, "target": nxt, "note": note})
            if nxt not in seen:
                seen.add(nxt)
                frontier.append((nxt, dep + 1))
    return rows


def history(con, id_or_title, limit=50):
    item = get_item(con, id_or_title, include_tombstones=True)
    title = item["title"] if item else str(id_or_title)
    oid = str(item["id"]) if item else str(id_or_title)
    limit = max(1, min(int(limit), 200))
    rows = con.execute(
        "SELECT * FROM memory_events WHERE title = ? OR object_id = ? ORDER BY id DESC LIMIT ?",
        (title, oid, limit),
    ).fetchall()
    return [dict(r) for r in rows]


class Conflict(Exception):
    def __init__(self, message, current=None):
        super().__init__(message)
        self.current = current


class NotFound(Exception):
    pass


class ValidationError(Exception):
    def __init__(self, message, code="validation_error"):
        super().__init__(message)
        self.code = code


def _require_write_fields(body: dict):
    title = (body.get("title") or "").strip()
    if not title:
        raise ValidationError("title is required")
    kind = body.get("kind") or "note"
    text = body.get("body") or ""
    tags = body.get("tags") or ""
    source = body.get("source") or "pluribus"
    wiki = body.get("wiki") or ""
    if looks_like_secret(title, text, tags, source, wiki):
        raise ValidationError("payload looks like a secret and was refused", code="secret_pattern")
    return title, kind, text, tags, source, wiki


def upsert_item(con, body, actor, role, src_ip=None, session_id=None, request_id=None):
    title, kind, text, tags, source, wiki = _require_write_fields(body)
    existing = con.execute("SELECT * FROM items WHERE title = ?", (title,)).fetchone()
    ts = now_iso()
    if existing is None:
        cur = con.execute(
            "INSERT INTO items(kind, title, body, tags, source, wiki, created_at, updated_at, "
            "version, created_by, updated_by) VALUES(?,?,?,?,?,?,?,?,1,?,?)",
            (kind, title, text, tags, source, wiki, ts, ts, actor, actor),
        )
        item_id = cur.lastrowid
        vec = embed_texts([f"{title}. {text} tags: {tags}"])[0]
        set_vector(con, item_id, vec)
        con.execute(
            "INSERT INTO entities(name, kind, item_id) VALUES(?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET kind=excluded.kind, item_id=excluded.item_id",
            (title, kind, item_id),
        )
        log_event(con, actor=actor, role=role, op="insert", object_type="item",
                  object_id=item_id, title=title, version_before=None, version_after=1,
                  patch={"kind": kind, "source": source}, session_id=session_id,
                  request_id=request_id, src_ip=src_ip)
        con.commit()
        _bump_cache()
        return dict(con.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone())
    if existing["tombstoned_at"]:
        raise Conflict("title is tombstoned; revive it instead", current=dict(existing))
    expected = body.get("version")
    if expected is None:
        raise ValidationError("version is required to update an existing item", code="version_required")
    if int(expected) != int(existing["version"]):
        raise Conflict("version conflict", current=dict(existing))
    new_ver = int(existing["version"]) + 1
    con.execute(
        "UPDATE items SET kind=?, body=?, tags=?, source=?, wiki=?, updated_at=?, version=?, updated_by=? "
        "WHERE id = ?",
        (kind, text, tags, source, wiki, ts, new_ver, actor, existing["id"]),
    )
    vec = embed_texts([f"{title}. {text} tags: {tags}"])[0]
    set_vector(con, existing["id"], vec)
    log_event(con, actor=actor, role=role, op="update", object_type="item",
              object_id=existing["id"], title=title, version_before=existing["version"],
              version_after=new_ver, session_id=session_id, request_id=request_id, src_ip=src_ip)
    con.commit()
    _bump_cache()
    return dict(con.execute("SELECT * FROM items WHERE id = ?", (existing["id"],)).fetchone())


def link_edge(con, body, actor, role, src_ip=None, session_id=None, request_id=None):
    src = (body.get("src") or "").strip()
    rel = (body.get("rel") or "").strip()
    dst = (body.get("dst") or "").strip()
    note = body.get("note") or ""
    if not src or not rel or not dst:
        raise ValidationError("src, rel, and dst are required")
    if looks_like_secret(src, rel, dst, note):
        raise ValidationError("payload looks like a secret and was refused", code="secret_pattern")
    ts = now_iso()
    existing = con.execute("SELECT * FROM edges WHERE src=? AND rel=? AND dst=?", (src, rel, dst)).fetchone()
    if existing is None:
        con.execute(
            "INSERT INTO edges(src, rel, dst, note, created_at, updated_at, version, created_by, updated_by) "
            "VALUES(?,?,?,?,?,?,1,?,?)",
            (src, rel, dst, note, ts, ts, actor, actor),
        )
        log_event(con, actor=actor, role=role, op="link", object_type="edge",
                  object_id=f"{src}|{rel}|{dst}", title=rel, version_after=1,
                  session_id=session_id, request_id=request_id, src_ip=src_ip)
        con.commit()
        _bump_cache()
        return dict(con.execute("SELECT * FROM edges WHERE src=? AND rel=? AND dst=?", (src, rel, dst)).fetchone())
    if existing["tombstoned_at"]:
        raise Conflict("edge is tombstoned; revive it instead", current=dict(existing))
    expected = body.get("version")
    if expected is None:
        raise ValidationError("version is required to update an existing edge", code="version_required")
    if int(expected) != int(existing["version"]):
        raise Conflict("version conflict", current=dict(existing))
    new_ver = int(existing["version"]) + 1
    con.execute(
        "UPDATE edges SET note=?, updated_at=?, version=?, updated_by=? WHERE src=? AND rel=? AND dst=?",
        (note, ts, new_ver, actor, src, rel, dst),
    )
    log_event(con, actor=actor, role=role, op="link", object_type="edge",
              object_id=f"{src}|{rel}|{dst}", title=rel, version_before=existing["version"],
              version_after=new_ver, session_id=session_id, request_id=request_id, src_ip=src_ip)
    con.commit()
    _bump_cache()
    return dict(con.execute("SELECT * FROM edges WHERE src=? AND rel=? AND dst=?", (src, rel, dst)).fetchone())


def tombstone_item(con, id_or_title, actor, role, src_ip=None, session_id=None, request_id=None):
    item = get_item(con, id_or_title, include_tombstones=True)
    if item is None:
        raise NotFound("item not found")
    if item["tombstoned_at"]:
        return item
    ts = now_iso()
    new_ver = int(item["version"]) + 1
    con.execute(
        "UPDATE items SET tombstoned_at=?, tombstoned_by=?, version=?, updated_at=?, updated_by=? WHERE id=?",
        (ts, actor, new_ver, ts, actor, item["id"]),
    )
    try:
        if USE_VEC0:
            con.execute("DELETE FROM item_vecs WHERE rowid = ?", (item["id"],))
        else:
            con.execute("DELETE FROM item_vecs_linear WHERE rowid_ = ?", (item["id"],))
    except sqlite3.Error:
        pass
    log_event(con, actor=actor, role=role, op="tombstone", object_type="item",
              object_id=item["id"], title=item["title"], version_before=item["version"],
              version_after=new_ver, session_id=session_id, request_id=request_id, src_ip=src_ip)
    con.commit()
    _bump_cache()
    return dict(con.execute("SELECT * FROM items WHERE id = ?", (item["id"],)).fetchone())


def revive_item(con, id_or_title, actor, role, src_ip=None, session_id=None, request_id=None):
    item = get_item(con, id_or_title, include_tombstones=True)
    if item is None:
        raise NotFound("item not found")
    if not item["tombstoned_at"]:
        return item
    ts = now_iso()
    new_ver = int(item["version"]) + 1
    con.execute(
        "UPDATE items SET tombstoned_at=NULL, tombstoned_by=NULL, version=?, updated_at=?, updated_by=? WHERE id=?",
        (new_ver, ts, actor, item["id"]),
    )
    vec = embed_texts([f"{item['title']}. {item['body'] or ''} tags: {item['tags'] or ''}"])[0]
    set_vector(con, item["id"], vec)
    log_event(con, actor=actor, role=role, op="revive", object_type="item",
              object_id=item["id"], title=item["title"], version_before=item["version"],
              version_after=new_ver, session_id=session_id, request_id=request_id, src_ip=src_ip)
    con.commit()
    _bump_cache()
    return dict(con.execute("SELECT * FROM items WHERE id = ?", (item["id"],)).fetchone())


def tombstone_edge(con, body, actor, role, src_ip=None, session_id=None, request_id=None):
    src, rel, dst = (body.get("src") or "").strip(), (body.get("rel") or "").strip(), (body.get("dst") or "").strip()
    if not src or not rel or not dst:
        raise ValidationError("src, rel, and dst are required")
    existing = con.execute("SELECT * FROM edges WHERE src=? AND rel=? AND dst=?", (src, rel, dst)).fetchone()
    if existing is None:
        raise NotFound("edge not found")
    if existing["tombstoned_at"]:
        return dict(existing)
    ts = now_iso()
    new_ver = int(existing["version"]) + 1
    con.execute(
        "UPDATE edges SET tombstoned_at=?, tombstoned_by=?, version=?, updated_at=?, updated_by=? "
        "WHERE src=? AND rel=? AND dst=?",
        (ts, actor, new_ver, ts, actor, src, rel, dst),
    )
    log_event(con, actor=actor, role=role, op="unlink", object_type="edge",
              object_id=f"{src}|{rel}|{dst}", title=rel, version_before=existing["version"],
              version_after=new_ver, session_id=session_id, request_id=request_id, src_ip=src_ip)
    con.commit()
    _bump_cache()
    return dict(con.execute("SELECT * FROM edges WHERE src=? AND rel=? AND dst=?", (src, rel, dst)).fetchone())
