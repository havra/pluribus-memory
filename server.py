#!/usr/bin/env python3
"""Pluribus LAN memory API: REST /v1 + streamable HTTP MCP /mcp. Bind the local host only."""
from __future__ import annotations

import contextvars
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

import anyio
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parent))
import authz
import db as P

HOST = os.environ.get("PLURIBUS_HOST", "10.0.0.20")
PORT = int(os.environ.get("PLURIBUS_PORT", "8692"))

mcp = FastMCP(
    "pluribus",
    host=HOST,
    port=PORT,
    stateless_http=True,
    json_response=True,
    sse_path="/sse",
    streamable_http_path="/mcp",
)

_PUBLIC_KEYS = (
    "id", "kind", "title", "body", "tags", "source", "wiki", "created_at",
    "updated_at", "version", "created_by", "updated_by", "tombstoned_at",
    "tombstoned_by", "score",
)


def _client(request: Request):
    return request.scope.get("pluribus_client")


def _src_ip(request: Request) -> str | None:
    if request.client:
        return request.client.host
    return None


def _err(status: int, code: str, message: str, extra: dict | None = None):
    body = {"error": code, "message": message}
    if extra:
        body.update(extra)
    return JSONResponse(body, status_code=status)


def _secret_in(body: dict | None):
    if not body:
        return False
    parts = [str(body.get(k) or "") for k in ("title", "body", "tags", "source", "wiki", "note", "src", "dst", "rel")]
    return P.looks_like_secret(*parts)


def _writes_or_reject(body: dict | None = None):
    # Secret filter runs even in read-only, so a leaky payload is refused (400) rather
    # than only hitting writes_disabled (405).
    if _secret_in(body):
        return _err(400, "secret_pattern", "payload looks like a secret and was refused")
    if not P.writes_enabled():
        return _err(405, "writes_disabled", "Pluribus is in read-only mode")
    return None


def _require_write(client):
    if not client or client["role"] != "write":
        return _err(403, "forbidden", "this key cannot write")
    return None


def _item_public(d: dict) -> dict:
    return {k: d[k] for k in _PUBLIC_KEYS if k in d}


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> Response:
    return JSONResponse({"status": "ok", "service": "pluribus"})


def _stats_sync() -> dict:
    with P.session(query_only=True) as con:
        c = P.counts(con)
        return {
            "items": c["items"],
            "entities": c["entities"],
            "edges": c["edges"],
            "vectors": c["vectors"],
            "embed_model": P.meta_get(con, "embed_model", P.EMBED_MODEL),
            "embed_dim": int(P.meta_get(con, "embed_dim", str(P.DIM))),
            "schema_version": int(P.meta_get(con, "schema_version", str(P.SCHEMA_VERSION))),
            "writes_enabled": P.writes_enabled(),
            "seeded_from": P.meta_get(con, "seeded_from"),
            "seeded_at": P.meta_get(con, "seeded_at"),
            "journal_mode": con.execute("PRAGMA journal_mode").fetchone()[0],
        }


@mcp.custom_route("/v1/stats", methods=["GET"])
async def rest_stats(request: Request) -> Response:
    data = await anyio.to_thread.run_sync(_stats_sync)
    return JSONResponse(data)


def _search_sync(q: str, k: int, mode: str, include: bool) -> list[dict]:
    with P.session(query_only=True) as con:
        rows = P.search(con, q, k=k, mode=mode, include_tombstones=include)
        return [_item_public(r) for r in rows]


@mcp.custom_route("/v1/search", methods=["GET"])
async def rest_search(request: Request) -> Response:
    q = request.query_params.get("q") or ""
    if not q.strip():
        return _err(400, "validation_error", "q is required")
    k = int(request.query_params.get("k") or 5)
    mode = request.query_params.get("mode") or "hybrid"
    include = request.query_params.get("include_tombstones") in {"1", "true"}
    results = await anyio.to_thread.run_sync(_search_sync, q, k, mode, include)
    return JSONResponse({"query": q, "results": results})


def _get_item_sync(ident: str, include: bool) -> tuple[str, dict | None]:
    with P.session(query_only=True) as con:
        item = P.get_item(con, ident, include_tombstones=True)
        if item is None:
            return "not_found", None
        if (not include) and item.get("tombstoned_at"):
            return "tombstoned", None
        return "ok", _item_public(item)


@mcp.custom_route("/v1/items/{id_or_title}", methods=["GET"])
async def rest_item(request: Request) -> Response:
    ident = request.path_params["id_or_title"]
    include = request.query_params.get("include_tombstones") in {"1", "true"}
    status, item = await anyio.to_thread.run_sync(_get_item_sync, ident, include)
    if status == "tombstoned":
        return _err(410, "tombstoned", "item is tombstoned")
    if status == "not_found":
        return _err(404, "not_found", "item not found")
    return JSONResponse({"item": item})


def _neighbors_sync(ident: str, depth: int, include: bool) -> tuple[str, list[dict] | None]:
    with P.session(query_only=True) as con:
        rows = P.neighbors(con, ident, depth=depth, include_tombstones=include)
        if rows is None:
            return ident, None
        resolved = rows[0]["name"] if rows else ident
        return resolved, rows


@mcp.custom_route("/v1/items/{id_or_title}/neighbors", methods=["GET"])
async def rest_neighbors(request: Request) -> Response:
    ident = request.path_params["id_or_title"]
    depth = int(request.query_params.get("depth") or 2)
    include = request.query_params.get("include_tombstones") in {"1", "true"}
    name, rows = await anyio.to_thread.run_sync(_neighbors_sync, ident, depth, include)
    if rows is None:
        return _err(404, "not_found", "entity not found")
    return JSONResponse({"name": name, "edges": rows})


def _history_sync(ident: str, limit: int = 50) -> list[dict]:
    with P.session(query_only=True) as con:
        return P.history(con, ident, limit=limit)


@mcp.custom_route("/v1/items/{id_or_title}/history", methods=["GET"])
async def rest_history(request: Request) -> Response:
    ident = request.path_params["id_or_title"]
    rows = await anyio.to_thread.run_sync(_history_sync, ident)
    return JSONResponse({"history": rows})


async def _read_json(request: Request) -> dict:
    try:
        data = await request.json()
    except Exception:
        raise ValueError("invalid json")
    if not isinstance(data, dict):
        raise ValueError("json object required")
    return data


def _upsert_sync(body: dict, client: dict, src_ip: str | None) -> dict:
    with P.session() as con:
        return P.upsert_item(
            con, body, actor=client["client_id"], role=client["role"],
            src_ip=src_ip, session_id=body.get("session_id"),
            request_id=body.get("request_id"),
        )


@mcp.custom_route("/v1/items", methods=["POST"])
async def rest_upsert(request: Request) -> Response:
    try:
        body = await _read_json(request)
    except ValueError as e:
        return _err(400, "validation_error", str(e))
    blocked = _writes_or_reject(body) or _require_write(_client(request))
    if blocked:
        return blocked
    client = _client(request)
    try:
        item = await anyio.to_thread.run_sync(_upsert_sync, body, client, _src_ip(request))
        return JSONResponse({"item": _item_public(item)})
    except P.ValidationError as e:
        return _err(400, e.code, str(e))
    except P.Conflict as e:
        return _err(409, "conflict", str(e), {"current": _item_public(e.current) if e.current else None})


def _link_sync(body: dict, client: dict, src_ip: str | None) -> dict:
    with P.session() as con:
        return P.link_edge(
            con, body, actor=client["client_id"], role=client["role"],
            src_ip=src_ip, session_id=body.get("session_id"),
            request_id=body.get("request_id"),
        )


@mcp.custom_route("/v1/edges", methods=["POST"])
async def rest_link(request: Request) -> Response:
    try:
        body = await _read_json(request)
    except ValueError as e:
        return _err(400, "validation_error", str(e))
    blocked = _writes_or_reject(body) or _require_write(_client(request))
    if blocked:
        return blocked
    client = _client(request)
    try:
        edge = await anyio.to_thread.run_sync(_link_sync, body, client, _src_ip(request))
        return JSONResponse({"edge": dict(edge)})
    except P.ValidationError as e:
        return _err(400, e.code, str(e))
    except P.Conflict as e:
        return _err(409, "conflict", str(e), {"current": e.current})


def _tombstone_item_sync(ident: str, body: dict, client: dict, src_ip: str | None) -> dict:
    with P.session() as con:
        return P.tombstone_item(
            con, ident, actor=client["client_id"], role=client["role"],
            src_ip=src_ip, session_id=body.get("session_id"),
            request_id=body.get("request_id"),
        )


@mcp.custom_route("/v1/items/{id_or_title}/tombstone", methods=["POST"])
async def rest_tombstone_item(request: Request) -> Response:
    blocked = _writes_or_reject() or _require_write(_client(request))
    if blocked:
        return blocked
    client = _client(request)
    try:
        body = {}
        if request.headers.get("content-type", "").startswith("application/json"):
            try:
                body = await _read_json(request)
            except ValueError:
                body = {}
        item = await anyio.to_thread.run_sync(
            _tombstone_item_sync, request.path_params["id_or_title"], body, client, _src_ip(request)
        )
        return JSONResponse({"item": _item_public(item)})
    except P.NotFound as e:
        return _err(404, "not_found", str(e))


def _tombstone_edge_sync(body: dict, client: dict, src_ip: str | None) -> dict:
    with P.session() as con:
        return P.tombstone_edge(
            con, body, actor=client["client_id"], role=client["role"],
            src_ip=src_ip, session_id=body.get("session_id"),
            request_id=body.get("request_id"),
        )


@mcp.custom_route("/v1/edges/tombstone", methods=["POST"])
async def rest_tombstone_edge(request: Request) -> Response:
    try:
        body = await _read_json(request)
    except ValueError as e:
        return _err(400, "validation_error", str(e))
    blocked = _writes_or_reject(body) or _require_write(_client(request))
    if blocked:
        return blocked
    client = _client(request)
    try:
        edge = await anyio.to_thread.run_sync(_tombstone_edge_sync, body, client, _src_ip(request))
        return JSONResponse({"edge": dict(edge)})
    except P.ValidationError as e:
        return _err(400, e.code, str(e))
    except P.NotFound as e:
        return _err(404, "not_found", str(e))


def _revive_sync(ident: str, body: dict, client: dict, src_ip: str | None) -> dict:
    with P.session() as con:
        return P.revive_item(
            con, ident, actor=client["client_id"], role=client["role"],
            src_ip=src_ip, session_id=body.get("session_id"),
            request_id=body.get("request_id"),
        )


@mcp.custom_route("/v1/items/{id_or_title}/revive", methods=["POST"])
async def rest_revive(request: Request) -> Response:
    blocked = _writes_or_reject() or _require_write(_client(request))
    if blocked:
        return blocked
    client = _client(request)
    body = {}
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            body = await _read_json(request)
        except ValueError:
            body = {}
    try:
        item = await anyio.to_thread.run_sync(
            _revive_sync, request.path_params["id_or_title"], body, client, _src_ip(request)
        )
        return JSONResponse({"item": _item_public(item)})
    except P.NotFound as e:
        return _err(404, "not_found", str(e))


# ---- MCP tools (names are pluribus_*, not semantic_*) ----
def _mcp_client() -> dict:
    # FastMCP tools don't get the HTTP request; actor is loaded from a context var set by middleware.
    return _CURRENT_CLIENT.get() or {"client_id": "unknown", "role": "read"}


_CURRENT_CLIENT: contextvars.ContextVar[dict | None] = contextvars.ContextVar("pluribus_client", default=None)


@mcp.tool()
def pluribus_search(query: str, k: int = 5, mode: str = "hybrid", include_tombstones: bool = False) -> str:
    """Search curated lab memory (hybrid, vector, or keyword). Omits tombstones unless include_tombstones is true."""
    with P.session(query_only=True) as con:
        rows = P.search(con, query, k=k, mode=mode, include_tombstones=include_tombstones)
        return json.dumps({"results": [_item_public(r) for r in rows]}, indent=2)


@mcp.tool()
def pluribus_get(id_or_title: str, include_tombstones: bool = False) -> str:
    """Get one memory item by id or exact title."""
    status, item = _get_item_sync(id_or_title, include_tombstones)
    if status == "tombstoned":
        return json.dumps({"error": "tombstoned"})
    if status == "not_found":
        return json.dumps({"error": "not_found"})
    return json.dumps({"item": item}, indent=2)


@mcp.tool()
def pluribus_neighbors(name: str, depth: int = 2, include_tombstones: bool = False) -> str:
    """Typed graph walk from an entity or item title."""
    with P.session(query_only=True) as con:
        rows = P.neighbors(con, name, depth=depth, include_tombstones=include_tombstones)
        if rows is None:
            return json.dumps({"error": "not_found"})
        return json.dumps({"edges": rows}, indent=2)


@mcp.tool()
def pluribus_stats() -> str:
    """Store counts, embed model, schema version, and writes-enabled flag. No key material."""
    with P.session(query_only=True) as con:
        c = P.counts(con)
        return json.dumps({
            "items": c["items"], "entities": c["entities"], "edges": c["edges"], "vectors": c["vectors"],
            "embed_model": P.meta_get(con, "embed_model", P.EMBED_MODEL),
            "embed_dim": int(P.meta_get(con, "embed_dim", str(P.DIM))),
            "schema_version": int(P.meta_get(con, "schema_version", str(P.SCHEMA_VERSION))),
            "writes_enabled": P.writes_enabled(),
        }, indent=2)


@mcp.tool()
def pluribus_history(id_or_title: str, limit: int = 50) -> str:
    """Provenance events for an item (by id or title)."""
    with P.session(query_only=True) as con:
        return json.dumps({"history": P.history(con, id_or_title, limit=limit)}, indent=2)


def _mcp_write_guard():
    if not P.writes_enabled():
        return json.dumps({"error": "writes_disabled"})
    client = _mcp_client()
    if client.get("role") != "write":
        return json.dumps({"error": "forbidden"})
    return None


@mcp.tool()
def pluribus_upsert_item(title: str, body: str = "", kind: str = "note", tags: str = "",
                         source: str = "pluribus", wiki: str = "", version: int | None = None,
                         session_id: str | None = None, request_id: str | None = None) -> str:
    """Create or update an item. Updates require the current version. Rejected while writes are disabled."""
    guard = _mcp_write_guard()
    if guard:
        return guard
    client = _mcp_client()
    payload: dict[str, Any] = {"title": title, "body": body, "kind": kind, "tags": tags,
                               "source": source, "wiki": wiki, "session_id": session_id,
                               "request_id": request_id}
    if version is not None:
        payload["version"] = version
    try:
        with P.session() as con:
            item = P.upsert_item(con, payload, actor=client["client_id"], role=client["role"],
                                 session_id=session_id, request_id=request_id)
            return json.dumps({"item": _item_public(item)}, indent=2)
    except P.ValidationError as e:
        return json.dumps({"error": e.code, "message": str(e)})
    except P.Conflict as e:
        return json.dumps({"error": "conflict", "message": str(e),
                           "current": _item_public(e.current) if e.current else None})


@mcp.tool()
def pluribus_link(src: str, rel: str, dst: str, note: str = "", version: int | None = None,
                  session_id: str | None = None, request_id: str | None = None) -> str:
    """Create or update an edge. Rejected while writes are disabled."""
    guard = _mcp_write_guard()
    if guard:
        return guard
    client = _mcp_client()
    payload: dict[str, Any] = {"src": src, "rel": rel, "dst": dst, "note": note,
                               "session_id": session_id, "request_id": request_id}
    if version is not None:
        payload["version"] = version
    try:
        with P.session() as con:
            edge = P.link_edge(con, payload, actor=client["client_id"], role=client["role"],
                               session_id=session_id, request_id=request_id)
            return json.dumps({"edge": dict(edge)}, indent=2)
    except P.ValidationError as e:
        return json.dumps({"error": e.code, "message": str(e)})
    except P.Conflict as e:
        return json.dumps({"error": "conflict", "message": str(e)})


@mcp.tool()
def pluribus_tombstone(id_or_title: str | None = None, src: str | None = None,
                       rel: str | None = None, dst: str | None = None,
                       session_id: str | None = None, request_id: str | None = None) -> str:
    """Soft-delete an item (id_or_title) or an edge (src, rel, dst). Rejected while writes are disabled."""
    guard = _mcp_write_guard()
    if guard:
        return guard
    client = _mcp_client()
    try:
        with P.session() as con:
            if id_or_title:
                item = P.tombstone_item(con, id_or_title, actor=client["client_id"], role=client["role"],
                                        session_id=session_id, request_id=request_id)
                return json.dumps({"item": _item_public(item)}, indent=2)
            edge = P.tombstone_edge(con, {"src": src, "rel": rel, "dst": dst},
                                    actor=client["client_id"], role=client["role"],
                                    session_id=session_id, request_id=request_id)
            return json.dumps({"edge": dict(edge)}, indent=2)
    except P.ValidationError as e:
        return json.dumps({"error": e.code, "message": str(e)})
    except P.NotFound as e:
        return json.dumps({"error": "not_found", "message": str(e)})


@mcp.tool()
def pluribus_revive(id_or_title: str, session_id: str | None = None, request_id: str | None = None) -> str:
    """Clear an item tombstone. Rejected while writes are disabled."""
    guard = _mcp_write_guard()
    if guard:
        return guard
    client = _mcp_client()
    try:
        with P.session() as con:
            item = P.revive_item(con, id_or_title, actor=client["client_id"], role=client["role"],
                                 session_id=session_id, request_id=request_id)
            return json.dumps({"item": _item_public(item)}, indent=2)
    except P.NotFound as e:
        return json.dumps({"error": "not_found", "message": str(e)})


_UNAUTH_BODY = b'{"error":"unauthorized","message":"missing or invalid bearer key"}'
_UNAUTH_HEADERS = [
    (b"content-type", b"application/json"),
    (b"content-length", str(len(_UNAUTH_BODY)).encode()),
]


class BearerAuthASGI:
    """Require Authorization: Bearer on every path except GET /health. Never logs key values."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope.get("path") or ""
            method = (scope.get("method") or "GET").upper()
            if not (method == "GET" and path == "/health"):
                auth_val = None
                for k, v in scope.get("headers") or ():
                    if k.lower() == b"authorization":
                        auth_val = v.decode("latin1")
                        break
                rec = authz.authenticate(auth_val)
                if rec is None:
                    await send({"type": "http.response.start", "status": 401, "headers": _UNAUTH_HEADERS})
                    await send({"type": "http.response.body", "body": _UNAUTH_BODY})
                    return
                scope = dict(scope)
                scope["pluribus_client"] = rec
                token = _CURRENT_CLIENT.set(rec)
                try:
                    await self.app(scope, receive, send)
                finally:
                    _CURRENT_CLIENT.reset(token)
                return
        await self.app(scope, receive, send)


def _on_sighup(signum, frame):
    try:
        names = authz.load_keys()
        print(f"[pluribus] SIGHUP reloaded {len(names)} keys by name", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"[pluribus] SIGHUP key reload failed: {type(e).__name__}: {e}", file=sys.stderr)


def main():
    os.umask(0o077)
    authz.load_keys()
    P.warmup()
    signal.signal(signal.SIGHUP, _on_sighup)
    inner = mcp.streamable_http_app()
    app = BearerAuthASGI(inner)
    import uvicorn
    print(f"[pluribus] binding {HOST}:{PORT} writes={int(P.writes_enabled())}", file=sys.stderr)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info", access_log=True)


if __name__ == "__main__":
    main()
