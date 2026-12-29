"""External MCP servers: storage, credentials, per-character access, and the
lazy `open_tools` gateway the characters see.

Token cost is the point of the design. A character's reply never carries the
tool schemas of every connected server. It carries ONE small tool,
`open_tools(server)`, whose description lists the servers that character may
use, one line each. When the model calls it, the agentic loop adds that
server's (enabled) tools for the rest of the reply. Same idea as the Notion
`open_notion` gateway, generalised to any number of servers.

Storage is one SQLite file (data/mcp_servers.db). Secrets (tokens, OAuth
tokens and client secrets, stdio env vars) are Fernet-encrypted with
MCP_SECRET_KEY, or a key generated into data/mcp_secret.key (0600) on first use.

Access is checked when a tool RUNS, not only when it's offered: the session id
comes from request.user on the backend, never from the model.

stdio servers run under bubblewrap: read-only /usr and /etc, a private /tmp,
and a per-server home. /home is not mounted, so a server can't read this
app's .env or any other secrets. With MCP_STDIO_SANDBOX=none they run
unsandboxed (local testing only).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shlex
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from cryptography.fernet import Fernet, InvalidToken
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from app.core.config import settings
from app.services import mcp_auth
from app.services.mcp_client import (
    AuthRequired, MCPError, SseConnection, StdioConnection, StreamableHttpConnection,
    content_to_text,
)

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
_DATA = _ROOT / "data"
_DB_FILE = _DATA / "mcp_servers.db"
_KEY_FILE = _DATA / "mcp_secret.key"
_STDIO_HOME = _DATA / "mcp_stdio"

GATEWAY_TOOL_NAME = "open_tools"
ALL_CHARACTERS = "*"

# Status values shown in the UI.
CONNECTED = "connected"
NEEDS_OAUTH = "needs_oauth"
NEEDS_CLIENT = "needs_client"
NEEDS_TOKEN = "needs_token"
TOKEN_REJECTED = "token_rejected"
NEEDS_ENV = "needs_env"
ERROR = "error"
PENDING = "pending"

_lock = threading.Lock()
_conn: Optional[sqlite3.Connection] = None
_fernet: Optional[Fernet] = None
_key: str = ""

# Live connections (Streamable HTTP sessions and stdio processes), by server id.
_pool: dict[int, Any] = {}
_pool_used: dict[int, float] = {}
_pool_locks: dict[int, asyncio.Lock] = {}
_refresh_locks: dict[int, asyncio.Lock] = {}
_reaper: Optional[asyncio.Task] = None

# OAuth flows waiting for their callback: state -> details. In memory: a flow
# that straddles a restart just has to be started again.
_pending_oauth: dict[str, dict] = {}
OAUTH_STATE_TTL = 15 * 60


def is_enabled() -> bool:
    return bool(settings.enable_external_mcp)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _db() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _DATA.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(str(_DB_FILE), check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS servers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                slug TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL,              -- remote | stdio
                transport TEXT,                  -- http | sse | auto (remote only)
                url TEXT,
                command TEXT,                    -- stdio: argv as JSON list
                description TEXT NOT NULL DEFAULT '',
                enabled INTEGER NOT NULL DEFAULT 1,
                auth_kind TEXT NOT NULL DEFAULT 'none',  -- none | bearer | header | oauth
                secrets TEXT,                    -- Fernet(JSON)
                oauth_meta TEXT,                 -- JSON, discovery result (not secret)
                status TEXT NOT NULL DEFAULT 'pending',
                status_detail TEXT NOT NULL DEFAULT '',
                server_info TEXT,                -- JSON
                instructions TEXT NOT NULL DEFAULT '',
                tools TEXT,                      -- JSON list, as the server sent them
                tools_updated REAL,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tool_settings (
                server_id INTEGER NOT NULL,
                tool TEXT NOT NULL,
                enabled INTEGER NOT NULL,
                PRIMARY KEY (server_id, tool)
            );
            CREATE TABLE IF NOT EXISTS access (
                server_id INTEGER NOT NULL,
                character TEXT NOT NULL,
                PRIMARY KEY (server_id, character)
            );
            """
        )
        _conn.commit()
    return _conn


def _crypto() -> Fernet:
    global _fernet, _key
    if _fernet is None:
        key = settings.mcp_secret_key.strip()
        if not key:
            _DATA.mkdir(parents=True, exist_ok=True)
            if _KEY_FILE.exists():
                key = _KEY_FILE.read_text().strip()
            else:
                key = Fernet.generate_key().decode()
                fd = os.open(str(_KEY_FILE), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(key)
        _fernet = Fernet(key.encode())
        _key = key
    return _fernet


def secret_key_bytes() -> bytes:
    """Stable secret for signing the admin session cookie."""
    _crypto()
    return hashlib.sha256(b"mcp-admin-session:" + _key.encode()).digest()


def _enc(obj: dict) -> str:
    return _crypto().encrypt(json.dumps(obj).encode()).decode()


def _dec(blob: Optional[str]) -> dict:
    if not blob:
        return {}
    try:
        return json.loads(_crypto().decrypt(blob.encode()))
    except (InvalidToken, ValueError):
        logger.error("Could not decrypt MCP server secrets (was MCP_SECRET_KEY changed?)")
        return {}


def _row(server_id: int) -> Optional[sqlite3.Row]:
    with _lock:
        return _db().execute("SELECT * FROM servers WHERE id=?", (server_id,)).fetchone()


def _update(server_id: int, **fields) -> None:
    if not fields:
        return
    fields["updated"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    with _lock:
        _db().execute(f"UPDATE servers SET {cols} WHERE id=?", (*fields.values(), server_id))
        _db().commit()


def _secrets(server_id: int) -> dict:
    row = _row(server_id)
    return _dec(row["secrets"]) if row else {}


def _save_secrets(server_id: int, data: dict) -> None:
    _update(server_id, secrets=_enc(data))


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:24].strip("_")
    return s or "server"


def _unique_slug(name: str, exclude_id: Optional[int] = None) -> str:
    base = _slugify(name)
    slug, n = base, 2
    with _lock:
        while True:
            row = _db().execute("SELECT id FROM servers WHERE slug=?", (slug,)).fetchone()
            if not row or row["id"] == exclude_id:
                return slug
            slug = f"{base[:21]}_{n}"
            n += 1


# ---------------------------------------------------------------------------
# Characters + access
# ---------------------------------------------------------------------------

def known_characters() -> list[dict]:
    """Characters the admin can grant access to: the Telegram roster (names and
    session ids only; the file also holds bot tokens, which are never read
    out), plus any other id that already has a grant."""
    out: dict[str, str] = {}
    path = Path(settings.mcp_characters_file)
    if not path.is_absolute():
        path = (_ROOT / path).resolve()
    try:
        data = json.loads(path.read_text())
        entries = data if isinstance(data, list) else list(data.values())
        for e in entries:
            if isinstance(e, dict) and e.get("session_id"):
                out[str(e["session_id"])] = str(e.get("ST_name") or e["session_id"])
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.warning(f"Could not read characters file {path}: {e}")
    with _lock:
        for r in _db().execute("SELECT DISTINCT character FROM access WHERE character != ?",
                               (ALL_CHARACTERS,)):
            out.setdefault(r["character"], r["character"])
    return [{"id": k, "name": v} for k, v in sorted(out.items(), key=lambda kv: kv[1].lower())]


def get_access(server_id: int) -> list[str]:
    with _lock:
        return [r["character"] for r in
                _db().execute("SELECT character FROM access WHERE server_id=?", (server_id,))]


def set_access(server_id: int, characters: list[str]) -> list[str]:
    clean = sorted({c.strip() for c in characters if c and c.strip()})
    with _lock:
        _db().execute("DELETE FROM access WHERE server_id=?", (server_id,))
        _db().executemany("INSERT INTO access (server_id, character) VALUES (?, ?)",
                          [(server_id, c) for c in clean])
        _db().commit()
    return clean


def _allowed(server_id: int, chat_id: str) -> bool:
    with _lock:
        return _db().execute(
            "SELECT 1 FROM access WHERE server_id=? AND character IN (?, ?)",
            (server_id, chat_id, ALL_CHARACTERS)).fetchone() is not None


# ---------------------------------------------------------------------------
# Tools: defaults, naming, schemas
# ---------------------------------------------------------------------------

_DESTRUCTIVE_NAME = re.compile(
    r"(^|[_\-.\s])(delete|remove|destroy|drop|purge|erase|wipe|revoke|terminate|kill|truncate)",
    re.IGNORECASE)


def default_tool_enabled(tool: dict) -> bool:
    """Tools that say they're destructive, or are named like it, start off.
    Only an explicit destructiveHint counts: the spec's default for a tool with
    no annotations is 'destructive', which would switch off almost everything."""
    ann = tool.get("annotations") or {}
    if ann.get("readOnlyHint") is True:
        return True
    if ann.get("destructiveHint") is True:
        return False
    return not _DESTRUCTIVE_NAME.search(tool.get("name", ""))


def _tool_flags(server_id: int) -> dict[str, bool]:
    with _lock:
        return {r["tool"]: bool(r["enabled"]) for r in
                _db().execute("SELECT tool, enabled FROM tool_settings WHERE server_id=?", (server_id,))}


def set_tool_flags(server_id: int, flags: dict[str, bool]) -> None:
    with _lock:
        _db().executemany(
            "INSERT INTO tool_settings (server_id, tool, enabled) VALUES (?, ?, ?) "
            "ON CONFLICT(server_id, tool) DO UPDATE SET enabled=excluded.enabled",
            [(server_id, t, 1 if v else 0) for t, v in flags.items()])
        _db().commit()


def _cached_tools(row) -> list[dict]:
    try:
        return json.loads(row["tools"]) if row and row["tools"] else []
    except ValueError:
        return []


def _enabled_tools(row) -> list[dict]:
    flags = _tool_flags(row["id"])
    return [t for t in _cached_tools(row)
            if not t.get("_schema_error") and flags.get(t["name"], default_tool_enabled(t))]


def exposed_name(slug: str, tool: str) -> str:
    """`slug__tool`, limited to what every provider accepts: [A-Za-z0-9_-]{1,64}."""
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", tool)
    name = f"{slug}__{clean}"
    if len(name) > 64:
        digest = hashlib.sha1(tool.encode()).hexdigest()[:6]
        name = f"{slug}__{clean[:64 - len(slug) - 9]}_{digest}"
    return name


def _schema(tool: dict) -> dict:
    schema = tool.get("inputSchema")
    if not isinstance(schema, dict):
        schema = {}
    schema = {k: v for k, v in schema.items() if k not in ("$schema",)}
    schema["type"] = "object"
    if not isinstance(schema.get("properties"), dict):
        schema["properties"] = {}
    return schema


def _openai_tool(slug: str, server_name: str, tool: dict) -> dict:
    desc = (tool.get("description") or tool.get("title") or tool["name"]).strip()
    return {
        "type": "function",
        "function": {
            "name": exposed_name(slug, tool["name"]),
            "description": f"[{server_name}] {desc}"[:1024],
            "parameters": _schema(tool),
        },
    }


# ---------------------------------------------------------------------------
# Servers: create / read / update / delete
# ---------------------------------------------------------------------------

def _public(row) -> dict:
    sec = _dec(row["secrets"])
    tools = _cached_tools(row)
    flags = _tool_flags(row["id"])
    oauth_meta = json.loads(row["oauth_meta"]) if row["oauth_meta"] else None
    try:
        argv = json.loads(row["command"]) if row["command"] else []
    except ValueError:
        argv = []
    return {
        "id": row["id"],
        "name": row["name"],
        "slug": row["slug"],
        "kind": row["kind"],
        "transport": row["transport"],
        "url": row["url"],
        "command": argv,
        "env_keys": sorted((sec.get("env") or {}).keys()),
        "description": row["description"],
        "enabled": bool(row["enabled"]),
        "auth_kind": row["auth_kind"],
        "has_token": bool(sec.get("token")),
        "header_name": sec.get("header_name", ""),
        "has_client": bool((sec.get("oauth_client") or {}).get("client_id")),
        "client_source": (sec.get("oauth_client") or {}).get("source", ""),
        "oauth": {
            "issuer": oauth_meta.get("issuer"),
            "scope": oauth_meta.get("scope", ""),
            "can_register": bool((oauth_meta.get("metadata") or {}).get("registration_endpoint")),
        } if oauth_meta else None,
        "token_info": mcp_auth.summarize_tokens(sec.get("oauth_tokens")),
        "status": row["status"],
        "status_detail": row["status_detail"],
        "server_info": json.loads(row["server_info"]) if row["server_info"] else {},
        "instructions": row["instructions"],
        "tools": [{
            "name": t["name"],
            "exposed_name": exposed_name(row["slug"], t["name"]),
            "title": t.get("title") or (t.get("annotations") or {}).get("title") or "",
            "description": (t.get("description") or "")[:600],
            "enabled": not t.get("_schema_error") and flags.get(t["name"], default_tool_enabled(t)),
            "default_enabled": default_tool_enabled(t),
            "read_only": bool((t.get("annotations") or {}).get("readOnlyHint")),
            "destructive": bool((t.get("annotations") or {}).get("destructiveHint")),
            "schema_error": t.get("_schema_error", ""),
        } for t in tools],
        "tools_updated": row["tools_updated"],
        "access": get_access(row["id"]),
        "running": bool(row["kind"] == "stdio" and isinstance(_pool.get(row["id"]), StdioConnection)
                        and _pool[row["id"]].alive),
        "created": row["created"],
        "updated": row["updated"],
    }


def list_servers() -> list[dict]:
    with _lock:
        rows = _db().execute("SELECT * FROM servers ORDER BY name COLLATE NOCASE").fetchall()
    out = []
    for r in rows:
        try:
            out.append(_public(r))
        except Exception as e:
            # Still listed, so the admin can see it and delete it.
            logger.warning(f"MCP server {r['id']} unreadable: {e}")
            out.append({"id": r["id"], "name": r["name"], "slug": r["slug"], "kind": r["kind"],
                        "transport": r["transport"], "url": r["url"], "command": [], "env_keys": [],
                        "description": "", "enabled": bool(r["enabled"]), "auth_kind": r["auth_kind"],
                        "has_token": False, "header_name": "", "has_client": False, "client_source": "",
                        "oauth": None, "token_info": {}, "status": ERROR,
                        "status_detail": f"Stored data for this server couldn't be read ({type(e).__name__}).",
                        "server_info": {}, "instructions": "", "tools": [], "tools_updated": None,
                        "access": [], "running": False, "created": r["created"], "updated": r["updated"]})
    return out


def get_server(server_id: int) -> Optional[dict]:
    row = _row(server_id)
    return _public(row) if row else None


def _validate_url(url: str) -> str:
    url = (url or "").strip()
    if not re.match(r"^https?://[^\s/]+", url):
        raise ValueError("Enter a full URL starting with https:// (or http:// for local servers)")
    return url


def parse_command(command: Any) -> list[str]:
    if isinstance(command, list):
        argv = [str(a) for a in command if str(a) != ""]
    else:
        argv = shlex.split(str(command or ""))
    if not argv:
        raise ValueError("Enter the command that starts the server, e.g. npx -y @some/mcp-server")
    return argv


def create_server(name: str, kind: str, url: str = "", command: Any = None,
                  env: Optional[dict] = None, description: str = "",
                  transport: str = "auto") -> dict:
    name = (name or "").strip()[:60]
    if not name:
        raise ValueError("Give the server a name")
    if kind not in ("remote", "stdio"):
        raise ValueError("kind must be remote or stdio")
    if transport not in ("auto", "http", "sse"):
        transport = "auto"
    now = time.time()
    sec: dict = {}
    if kind == "remote":
        url = _validate_url(url)
        argv_json = None
    else:
        argv_json = json.dumps(parse_command(command))
        url = None
        transport = None
        sec["env"] = {str(k).strip(): str(v) for k, v in (env or {}).items() if str(k).strip()}
    slug = _unique_slug(name)
    with _lock:
        cur = _db().execute(
            "INSERT INTO servers (name, slug, kind, transport, url, command, description, "
            "secrets, status, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (name, slug, kind, transport, url, argv_json, (description or "").strip()[:200],
             _enc(sec), PENDING, now, now))
        _db().commit()
        return {"id": cur.lastrowid}


async def update_server(server_id: int, **changes) -> dict:
    row = _row(server_id)
    if not row:
        raise KeyError(server_id)
    fields: dict = {}
    reconnect = False
    if "name" in changes and changes["name"] is not None:
        name = str(changes["name"]).strip()[:60]
        if not name:
            raise ValueError("Name can't be empty")
        fields["name"] = name
    if "description" in changes and changes["description"] is not None:
        fields["description"] = str(changes["description"]).strip()[:200]
    if "enabled" in changes and changes["enabled"] is not None:
        fields["enabled"] = 1 if changes["enabled"] else 0
    if row["kind"] == "remote" and changes.get("url"):
        url = _validate_url(changes["url"])
        if url != row["url"]:
            fields["url"] = url
            fields["oauth_meta"] = None
            reconnect = True
    if row["kind"] == "remote" and changes.get("transport") in ("auto", "http", "sse"):
        if changes["transport"] != row["transport"]:
            fields["transport"] = changes["transport"]
            reconnect = True
    if row["kind"] == "stdio" and changes.get("command") is not None:
        argv_json = json.dumps(parse_command(changes["command"]))
        if argv_json != row["command"]:
            fields["command"] = argv_json
            reconnect = True
    _update(server_id, **fields)
    if row["kind"] == "stdio" and changes.get("env") is not None:
        sec = _secrets(server_id)
        old = sec.get("env") or {}
        new = {}
        for k, v in changes["env"].items():
            k = str(k).strip()
            if not k:
                continue
            # The UI never receives env values; None/"__keep__" means "unchanged".
            new[k] = old.get(k, "") if v is None or v == "__keep__" else str(v)
        sec["env"] = new
        _save_secrets(server_id, sec)
        reconnect = True
    if reconnect:
        await _drop_connection(server_id)
    return get_server(server_id)


async def delete_server(server_id: int) -> None:
    await _drop_connection(server_id)
    with _lock:
        _db().execute("DELETE FROM servers WHERE id=?", (server_id,))
        _db().execute("DELETE FROM tool_settings WHERE server_id=?", (server_id,))
        _db().execute("DELETE FROM access WHERE server_id=?", (server_id,))
        _db().commit()
    home = _STDIO_HOME / str(server_id)
    if home.exists():
        await asyncio.to_thread(shutil.rmtree, home, True)


async def set_credentials(server_id: int, mode: str, token: str = "", header_name: str = "") -> dict:
    """mode: bearer | header | none."""
    sec = _secrets(server_id)
    for k in ("token", "header_name"):
        sec.pop(k, None)
    if mode == "bearer":
        token = (token or "").strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        if not token:
            raise ValueError("Paste the token")
        sec["token"] = token
    elif mode == "header":
        header_name = (header_name or "").strip()
        if not re.match(r"^[A-Za-z0-9-]{1,64}$", header_name):
            raise ValueError("Header name can only use letters, numbers and dashes")
        if not (token or "").strip():
            raise ValueError("Paste the header value")
        sec["token"] = token.strip()
        sec["header_name"] = header_name
    elif mode != "none":
        raise ValueError("Unknown credential type")
    _save_secrets(server_id, sec)
    _update(server_id, auth_kind=mode)
    await _drop_connection(server_id)
    return await detect(server_id)


async def disconnect(server_id: int) -> dict:
    """Forget every credential (keeps the server and its settings)."""
    sec = _secrets(server_id)
    for k in ("token", "header_name", "oauth_tokens"):
        sec.pop(k, None)
    _save_secrets(server_id, sec)
    _update(server_id, auth_kind="none")
    await _drop_connection(server_id)
    return await detect(server_id)


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------

def _headers_provider(server_id: int):
    async def provide() -> dict:
        row = _row(server_id)
        if not row:
            return {}
        kind = row["auth_kind"]
        sec = _dec(row["secrets"])
        if kind == "bearer" and sec.get("token"):
            return {"Authorization": f"Bearer {sec['token']}"}
        if kind == "header" and sec.get("token") and sec.get("header_name"):
            return {sec["header_name"]: sec["token"]}
        if kind == "oauth":
            tokens = await _fresh_oauth_tokens(server_id)
            if tokens:
                return {"Authorization": f"Bearer {tokens['access_token']}"}
        return {}
    return provide


async def _fresh_oauth_tokens(server_id: int, force: bool = False) -> Optional[dict]:
    lock = _refresh_locks.setdefault(server_id, asyncio.Lock())
    async with lock:
        row = _row(server_id)
        sec = _dec(row["secrets"]) if row else {}
        tokens = sec.get("oauth_tokens")
        if not tokens:
            return None
        expiring = tokens.get("expires_at") and tokens["expires_at"] - 60 < time.time()
        if not (force or expiring):
            return tokens
        if not tokens.get("refresh_token") or not row["oauth_meta"]:
            return tokens if not force else None
        meta = json.loads(row["oauth_meta"])
        used = tokens["refresh_token"]
        try:
            new = await mcp_auth.refresh(meta["metadata"], sec.get("oauth_client") or {},
                                         used, meta["resource"])
        except Exception as e:
            logger.warning(f"MCP server {server_id}: token refresh failed: {e}")
            return None if force else tokens
        # The admin may have disconnected, signed in again or changed other
        # secrets while we waited: re-read, and only replace the tokens we used.
        current = _secrets(server_id)
        if (current.get("oauth_tokens") or {}).get("refresh_token") != used:
            return current.get("oauth_tokens")
        current["oauth_tokens"] = new
        _save_secrets(server_id, current)
        logger.info(f"MCP server {server_id}: OAuth token refreshed")
        return new


def _sandbox_available() -> bool:
    if shutil.which("bwrap") is None:
        return False
    return network_mode() == "host" or shutil.which("pasta") is not None


def network_mode() -> str:
    """isolated: own network namespace via pasta, internet only, no host
    loopback (so no /v1/, Notion MCP, admin login...). host: share the host's
    network (local testing / machines without passt)."""
    return "host" if (settings.mcp_stdio_network or "").lower() == "host" else "isolated"


def _sandbox_resolv_conf() -> Path:
    """resolv.conf for the isolated sandbox. The host's stub resolver lives on
    127.0.0.53, which the sandbox can't reach, so point at the real upstream."""
    servers = []
    for src in ("/run/systemd/resolve/resolv.conf", "/etc/resolv.conf"):
        try:
            for line in Path(src).read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "nameserver" and not parts[1].startswith(("127.", "::1")):
                    servers.append(parts[1])
        except OSError:
            continue
        if servers:
            break
    servers = list(dict.fromkeys(servers))[:3] or ["1.1.1.1", "8.8.8.8"]
    path = _STDIO_HOME / "resolv.conf"
    _STDIO_HOME.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"nameserver {ns}\n" for ns in servers))
    return path


def sandbox_mode() -> str:
    mode = (settings.mcp_stdio_sandbox or "bwrap").lower()
    return "none" if mode == "none" else "bwrap"


def _stdio_spawn(server_id: int, argv: list[str], env: dict) -> tuple[list[str], dict, str]:
    home = _STDIO_HOME / str(server_id)
    home.mkdir(parents=True, exist_ok=True)
    base_env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LANG": "C.UTF-8",
        "TMPDIR": "/tmp",
        "NPM_CONFIG_UPDATE_NOTIFIER": "false",
        "NO_UPDATE_NOTIFIER": "1",
    }
    if sandbox_mode() == "none":
        full_env = {**base_env, "HOME": str(home), **env}
        return argv, full_env, str(home)
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise MCPError("stdio servers run inside a bubblewrap sandbox, and bwrap is not "
                       "installed on this machine (apt install bubblewrap).")
    isolated = network_mode() == "isolated"
    prefix: list[str] = []
    if isolated:
        pasta = shutil.which("pasta")
        if not pasta:
            raise MCPError("stdio servers get their own network through pasta, which is not "
                           "installed (apt install passt), or set MCP_STDIO_NETWORK=host.")
        # Own user+network namespace with internet access. No host loopback
        # mapping and no port forwarding in either direction, so nothing
        # listening on this machine is reachable from inside.
        prefix = [pasta, "--config-net", "--quiet", "--no-map-gw",
                  "-t", "none", "-u", "none", "-T", "none", "-U", "none", "--"]
        unshare = ["--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
                   "--unshare-cgroup-try"]
    else:
        unshare = ["--unshare-all", "--share-net"]
    args = prefix + [bwrap, "--die-with-parent", "--new-session", *unshare,
                     "--ro-bind", "/usr", "/usr"]
    for d in ("/bin", "/sbin", "/lib", "/lib64", "/lib32"):
        if os.path.islink(d):
            args += ["--symlink", os.readlink(d), d]
        elif os.path.isdir(d):
            args += ["--ro-bind", d, d]
    args += ["--ro-bind", "/etc", "/etc", "--ro-bind-try", "/opt", "/opt"]
    if isolated:
        resolv = str(_sandbox_resolv_conf())
        etc_resolv = "/etc/resolv.conf"
        if os.path.islink(etc_resolv):
            target = os.path.normpath(os.path.join("/etc", os.readlink(etc_resolv)))
            args += ["--ro-bind", resolv, target]
        else:
            args += ["--ro-bind", resolv, etc_resolv]
    else:
        args += ["--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve"]
    args += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--bind", str(home), "/home/mcp", "--chdir", "/home/mcp",
             "--"]
    full_env = {**base_env, "HOME": "/home/mcp", **env}
    return args + argv, full_env, str(home)


def _new_connection(row) -> Any:
    if row["kind"] == "stdio":
        sec = _dec(row["secrets"])
        argv, env, cwd = _stdio_spawn(row["id"], json.loads(row["command"]), sec.get("env") or {})
        conn = StdioConnection(argv, env, cwd)
    else:
        provider = _headers_provider(row["id"])
        conn = (SseConnection(row["url"], provider) if row["transport"] == "sse"
                else StreamableHttpConnection(row["url"], provider))
    sid = row["id"]
    conn.on_tools_changed = lambda: _schedule_refresh(sid)
    return conn


_refreshing: dict[int, asyncio.Task] = {}


def _schedule_refresh(server_id: int) -> None:
    """One refresh at a time per server, however often it says its tools changed."""
    task = _refreshing.get(server_id)
    if task and not task.done():
        return
    _refreshing[server_id] = asyncio.create_task(_refresh_tools_quietly(server_id))


async def _refresh_tools_quietly(server_id: int) -> None:
    await asyncio.sleep(1.0)  # let a burst of notifications settle
    try:
        await refresh_tools(server_id)
    except Exception as e:
        logger.warning(f"MCP server {server_id}: tool refresh after list_changed failed: {e}")


async def _set_pool(server_id: int, conn) -> None:
    """Make `conn` the server's live connection, closing any other one, so a
    replaced stdio process can never be left running unowned."""
    old = _pool.get(server_id)
    _pool[server_id] = conn
    _pool_used[server_id] = time.time()
    _ensure_reaper()
    if old is not None and old is not conn:
        try:
            await old.close()
        except Exception:
            logger.debug("close failed", exc_info=True)


async def _drop_connection(server_id: int) -> None:
    conn = _pool.pop(server_id, None)
    _pool_used.pop(server_id, None)
    if conn is not None:
        try:
            await conn.close()
        except Exception:
            logger.debug("close failed", exc_info=True)


async def _with_connection(server_id: int, fn):
    """Run `fn(conn)` on the server's live connection, creating it if needed.
    Legacy SSE connections are opened and closed per use."""
    row = _row(server_id)
    if not row:
        raise MCPError("Server not found")
    if row["kind"] == "remote" and row["transport"] == "sse":
        conn = _new_connection(row)
        try:
            return await fn(conn)
        finally:
            await conn.close()
    lock = _pool_locks.setdefault(server_id, asyncio.Lock())
    async with lock:
        conn = _pool.get(server_id)
        if conn is None or (isinstance(conn, StdioConnection) and not conn.alive and conn.proc is not None):
            conn = _new_connection(row)
            await _set_pool(server_id, conn)
    _pool_used[server_id] = time.time()
    try:
        return await fn(conn)
    finally:
        _pool_used[server_id] = time.time()


def _ensure_reaper() -> None:
    global _reaper
    if _reaper is None or _reaper.done():
        try:
            _reaper = asyncio.get_running_loop().create_task(_reap_idle())
        except RuntimeError:
            pass


async def _reap_idle() -> None:
    """Stop stdio servers nobody has used for a while (they hold RAM)."""
    while True:
        await asyncio.sleep(60)
        limit = max(1, settings.mcp_stdio_idle_minutes) * 60
        now = time.time()
        for sid, conn in list(_pool.items()):
            if isinstance(conn, StdioConnection) and now - _pool_used.get(sid, now) > limit:
                logger.info(f"MCP server {sid}: stopping idle stdio process")
                await _drop_connection(sid)


async def shutdown() -> None:
    global _reaper
    if _reaper:
        _reaper.cancel()
        _reaper = None
    for sid in list(_pool):
        await _drop_connection(sid)


# ---------------------------------------------------------------------------
# Detection (the "figure out what this server needs" step)
# ---------------------------------------------------------------------------

_ENV_HINT = re.compile(r"(api[_ -]?key|token|secret|credential|unauthori[sz]ed|auth|"
                       r"environment variable|env var|missing required)", re.IGNORECASE)


def _schema_problem(tool: dict) -> str:
    """Why this tool's input schema isn't valid JSON Schema, or ''. A provider
    rejects the WHOLE request when one tool's schema is invalid, so such a tool
    is never offered to a character."""
    try:
        Draft202012Validator.check_schema(_schema(tool))
    except SchemaError as e:
        return e.message[:200]
    except Exception as e:
        return f"{type(e).__name__}"
    return ""


def _store_tools(server_id: int, result_tools: list, server_info: dict, instructions: str) -> None:
    for t in result_tools:
        problem = _schema_problem(t)
        if problem:
            t["_schema_error"] = problem
    _update(server_id, tools=json.dumps(result_tools), tools_updated=time.time(),
            server_info=json.dumps(server_info or {}), instructions=(instructions or "")[:2000])


async def detect(server_id: int) -> dict:
    """Connect with whatever credentials are stored and record what the server
    needs next. Returns the server's public view."""
    row = _row(server_id)
    if not row:
        raise KeyError(server_id)
    if row["kind"] == "stdio":
        return await _detect_stdio(row)

    sec = _dec(row["secrets"])
    auth_kind = row["auth_kind"]
    sent = auth_kind in ("bearer", "header") or (auth_kind == "oauth" and bool(sec.get("oauth_tokens")))
    await _drop_connection(server_id)
    result = await mcp_auth.probe(row["url"], _headers_provider(server_id), sent_credentials=sent,
                                  transport=row["transport"] or "auto")
    # An expired OAuth token: refresh once and try again before asking the admin.
    if result.kind == "oauth" and auth_kind == "oauth" and (sec.get("oauth_tokens") or {}).get("refresh_token"):
        if await _fresh_oauth_tokens(server_id, force=True):
            result = await mcp_auth.probe(row["url"], _headers_provider(server_id), sent_credentials=True,
                                          transport=row["transport"] or "auto")

    fields: dict = {"status_detail": result.detail or ""}
    if result.transport and (row["transport"] in (None, "auto")) and result.kind == "ok":
        fields["transport"] = result.transport
    if result.kind == "ok":
        fields["status"] = CONNECTED
        fields["status_detail"] = ""
        _store_tools(server_id, result.tools, result.server_info, result.instructions)
    elif result.kind == "oauth":
        fields["oauth_meta"] = json.dumps(result.oauth)
        fields["status"] = NEEDS_OAUTH
        if auth_kind == "oauth" and sec.get("oauth_tokens"):
            fields["status_detail"] = "The sign-in expired or was revoked. Connect again."
    elif result.kind == "token":
        fields["status"] = NEEDS_TOKEN
    elif result.kind == "token_rejected":
        fields["status"] = TOKEN_REJECTED
    else:
        fields["status"] = ERROR
    _update(server_id, **fields)
    return get_server(server_id)


async def _detect_stdio(row) -> dict:
    server_id = row["id"]
    await _drop_connection(server_id)
    conn = None
    try:
        conn = _new_connection(row)
        # Pooled BEFORE it starts: a server that announces tools/list_changed
        # while starting triggers a refresh, which must reuse this process
        # rather than spawn a second one.
        await _set_pool(server_id, conn)
        await conn.initialize(timeout=180.0)
        tools = await conn.list_tools(timeout=60.0)
    except Exception as e:
        tail = conn.stderr_text()[-1500:] if isinstance(conn, StdioConnection) else ""
        if conn is not None:
            if _pool.get(server_id) is conn:
                _pool.pop(server_id, None)
                _pool_used.pop(server_id, None)
            await conn.close()
        detail = str(e) if not tail or tail in str(e) else f"{e}\n{tail}"
        status = NEEDS_ENV if _ENV_HINT.search(tail or str(e)) else ERROR
        if status == NEEDS_ENV:
            detail = ("The server didn't start, and its output mentions credentials. It probably "
                      "needs an API key or token set as an environment variable.\n\n" + detail)
        _update(server_id, status=status, status_detail=detail[:4000])
        return get_server(server_id)
    _pool_used[server_id] = time.time()
    _store_tools(server_id, tools, conn.server_info, conn.instructions)
    _update(server_id, status=CONNECTED, status_detail="")
    return get_server(server_id)


async def refresh_tools(server_id: int) -> dict:
    row = _row(server_id)
    if not row:
        raise KeyError(server_id)

    async def _list(conn):
        return await conn.list_tools(timeout=60.0)
    try:
        tools = await _with_connection(server_id, _list)
    except AuthRequired:
        return await detect(server_id)
    except MCPError as e:
        _update(server_id, status=ERROR, status_detail=str(e)[:4000])
        return get_server(server_id)
    conn = _pool.get(server_id)
    _store_tools(server_id, tools, getattr(conn, "server_info", None) or
                 (json.loads(row["server_info"]) if row["server_info"] else {}),
                 getattr(conn, "instructions", "") or row["instructions"])
    _update(server_id, status=CONNECTED, status_detail="")
    return get_server(server_id)


# ---------------------------------------------------------------------------
# OAuth flow
# ---------------------------------------------------------------------------

def redirect_uri() -> str:
    base = (settings.mcp_public_base_url or "").rstrip("/")
    return f"{base}/tools-admin/oauth/callback"


def client_id_metadata_url() -> str:
    base = (settings.mcp_public_base_url or "").rstrip("/")
    return f"{base}/tools-admin/oauth/client.json"


CLIENT_NAME = "Emotional RAG characters"


async def start_oauth(server_id: int, client_id: str = "", client_secret: str = "") -> dict:
    """Returns {authorize_url} or {need_client: True, redirect_uri}."""
    row = _row(server_id)
    if not row:
        raise KeyError(server_id)
    if not settings.mcp_public_base_url:
        raise ValueError("MCP_PUBLIC_BASE_URL isn't set, so there's no address for the sign-in "
                         "to return to. Set it in .env and restart.")
    if not row["oauth_meta"]:
        await detect(server_id)
        row = _row(server_id)
        if not row["oauth_meta"]:
            raise ValueError("This server doesn't advertise OAuth sign-in.")
    meta = json.loads(row["oauth_meta"])
    asm = meta["metadata"]
    redirect = redirect_uri()
    sec = _dec(row["secrets"])
    client = sec.get("oauth_client") or {}

    if client_id.strip():
        client = {"client_id": client_id.strip(), "client_secret": client_secret.strip(),
                  "token_endpoint_auth_method": "", "registered_redirect_uri": redirect,
                  "source": "manual"}
    elif client and client.get("registered_redirect_uri") not in (None, redirect) and client.get("source") != "manual":
        client = {}  # registered for an old callback address; register again
    if not client.get("client_id"):
        if asm.get("registration_endpoint"):
            client = await mcp_auth.register_client(asm, redirect, CLIENT_NAME)
        elif asm.get("client_id_metadata_document_supported") and redirect.startswith("https://"):
            client = {"client_id": client_id_metadata_url(), "client_secret": "",
                      "token_endpoint_auth_method": "none", "registered_redirect_uri": redirect,
                      "source": "cimd"}
        else:
            _update(server_id, status=NEEDS_CLIENT,
                    status_detail="This server's sign-in needs an app you register with the "
                                  "provider. Create an OAuth app there, set its callback URL to "
                                  "the address below, then paste its client ID and secret.")
            return {"need_client": True, "redirect_uri": redirect, "server": get_server(server_id)}
    sec["oauth_client"] = client
    _save_secrets(server_id, sec)

    verifier, challenge = mcp_auth.pkce_pair()
    state = secrets.token_urlsafe(32)
    now = time.time()
    for s, p in list(_pending_oauth.items()):
        if now - p["created"] > OAUTH_STATE_TTL:
            _pending_oauth.pop(s, None)
    _pending_oauth[state] = {"server_id": server_id, "verifier": verifier,
                             "redirect_uri": redirect, "created": now}
    url = mcp_auth.build_authorize_url(asm, client["client_id"], redirect, state, challenge,
                                       meta.get("scope", ""), meta["resource"])
    return {"authorize_url": url}


async def finish_oauth(state: str, code: str) -> dict:
    pending = _pending_oauth.pop(state or "", None)
    if not pending or time.time() - pending["created"] > OAUTH_STATE_TTL:
        raise ValueError("This sign-in link expired or was already used. Start again from the admin page.")
    server_id = pending["server_id"]
    row = _row(server_id)
    if not row:
        raise ValueError("That server was deleted.")
    meta = json.loads(row["oauth_meta"])
    sec = _dec(row["secrets"])
    tokens = await mcp_auth.exchange_code(meta["metadata"], sec.get("oauth_client") or {}, code,
                                          pending["verifier"], pending["redirect_uri"], meta["resource"])
    sec["oauth_tokens"] = tokens
    _save_secrets(server_id, sec)
    _update(server_id, auth_kind="oauth")
    await _drop_connection(server_id)
    return await detect(server_id)


def fail_oauth(state: str) -> Optional[int]:
    pending = _pending_oauth.pop(state or "", None)
    return pending["server_id"] if pending else None


# ---------------------------------------------------------------------------
# What the chat path uses
# ---------------------------------------------------------------------------

def _servers_for(chat_id: str) -> list:
    with _lock:
        return _db().execute(
            "SELECT s.* FROM servers s JOIN access a ON a.server_id = s.id "
            "WHERE s.enabled=1 AND s.status=? AND a.character IN (?, ?) "
            "GROUP BY s.id ORDER BY s.name COLLATE NOCASE",
            (CONNECTED, chat_id, ALL_CHARACTERS)).fetchall()


def _summary(row) -> str:
    text = row["description"] or ""
    if not text:
        info = json.loads(row["server_info"]) if row["server_info"] else {}
        text = (row["instructions"] or "").split("\n")[0] or info.get("title") or info.get("name") or ""
    text = re.sub(r"\s+", " ", text).strip()
    return text[:140]


def gateway_tool(chat_id: str) -> list[dict]:
    """The single tool added to a reply, or [] when this character has no
    connected servers (then nothing at all is added to the prompt)."""
    if not is_enabled():
        return []
    rows = []
    for r in _servers_for(chat_id):
        try:
            if _enabled_tools(r):
                rows.append(r)
        except Exception as e:
            logger.warning(f"MCP server {r['id']} skipped in gateway: {e}")
    if not rows:
        return []
    lines = []
    for r in rows:
        summary = _summary(r)
        lines.append(f"- {r['slug']}: {r['name']}" + (f" - {summary}" if summary else ""))
    return [{
        "type": "function",
        "function": {
            "name": GATEWAY_TOOL_NAME,
            "description": (
                "Open one of the tool servers connected for you, to see and use its tools. "
                "After you open a server its tools become callable for the rest of this reply. "
                "Only open one when the request actually needs it.\nServers:\n" + "\n".join(lines)
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string", "enum": [r["slug"] for r in rows],
                               "description": "Which server to open"},
                },
                "required": ["server"],
            },
        },
    }]


def _find_server_for(chat_id: str, slug: str):
    for r in _servers_for(chat_id):
        if r["slug"] == slug:
            return r
    return None


async def expand(chat_id: str, args: dict) -> list[dict]:
    """Tools to add to the loop after `open_tools(server)`."""
    row = _find_server_for(chat_id, str((args or {}).get("server", "")))
    if not row:
        return []
    return [_openai_tool(row["slug"], row["name"], t) for t in _enabled_tools(row)]


def open_result(chat_id: str, args: dict) -> str:
    """The text the model gets back from calling open_tools."""
    slug = str((args or {}).get("server", ""))
    row = _find_server_for(chat_id, slug)
    if not row:
        names = ", ".join(r["slug"] for r in _servers_for(chat_id)) or "none"
        return f"There's no server called '{slug}' available to you. Available: {names}."
    tools = _enabled_tools(row)
    listing = "\n".join(
        f"- {exposed_name(row['slug'], t['name'])}: {(t.get('description') or '').strip()[:120]}"
        for t in tools)
    return f"Opened {row['name']}. These tools are now available; call them directly:\n{listing}"


def owns(tool_name: str) -> bool:
    return tool_name == GATEWAY_TOOL_NAME or "__" in tool_name


def _resolve(chat_id: str, name: str):
    slug = name.split("__", 1)[0]
    row = _find_server_for(chat_id, slug)
    if not row:
        return None, None
    for t in _enabled_tools(row):
        if exposed_name(row["slug"], t["name"]) == name:
            return row, t
    return row, None


async def call(chat_id: str, name: str, args: dict) -> str:
    """Run a tool the model called. Access is re-checked here."""
    if name == GATEWAY_TOOL_NAME:
        return open_result(chat_id, args)
    row, tool = _resolve(chat_id, name)
    if not row:
        return f"Error: tool '{name}' is not available to you."
    if not tool:
        return f"Error: '{name}' is not an enabled tool on {row['name']}."
    timeout = float(settings.mcp_tool_timeout_s)

    async def _run(conn):
        return await conn.call_tool(tool["name"], args or {}, timeout=timeout)
    server_id = row["id"]

    async def _attempt():
        try:
            return await _with_connection(server_id, _run)
        except AuthRequired as e:
            if e.status == 403:
                raise  # a permission problem with this call, handled below
            # Token expired between turns: refresh (OAuth) and retry once.
            if row["auth_kind"] == "oauth" and await _fresh_oauth_tokens(server_id, force=True):
                await _drop_connection(server_id)
                return await _with_connection(server_id, _run)
            raise
    try:
        # One deadline for everything a reply waits on here (a stdio restart
        # can take minutes on a cold npx cache, a refresh, a retry), so a slow
        # server costs at most this long and never the whole reply.
        result = await asyncio.wait_for(_attempt(), timeout=timeout + 5)
    except asyncio.TimeoutError:
        logger.warning(f"MCP tool {name} timed out after {timeout + 5:.0f}s")
        return f"Tool '{name}' failed: {row['name']} took too long to answer."
    except AuthRequired as e:
        if e.status == 403:
            why = mcp_auth.parse_www_authenticate(e.www_authenticate)
            return (f"Tool '{name}' failed: permission denied"
                    + (f" ({why.get('error_description') or why.get('error')})" if why.get("error") else "")
                    + ". The account connected to this server isn't allowed to do that.")
        _update(server_id, status=NEEDS_OAUTH if row["auth_kind"] == "oauth" else TOKEN_REJECTED,
                status_detail="The server rejected our credentials while a character was using it.")
        await _drop_connection(server_id)
        return (f"Tool '{name}' failed: {row['name']} needs to be reconnected by the admin. "
                "Tell the user it isn't available right now.")
    except MCPError as e:
        logger.warning(f"MCP tool {name} failed: {e}")
        if isinstance(_pool.get(server_id), StdioConnection) and not _pool[server_id].alive:
            await _drop_connection(server_id)
        return f"Tool '{name}' failed: {str(e)[:500]}"
    except Exception as e:
        logger.warning(f"MCP tool {name} raised", exc_info=True)
        return f"Tool '{name}' failed: {type(e).__name__}"
    logger.info("MCP tool call", extra={"chat_id": chat_id, "server": row["slug"],
                                        "tool": tool["name"], "is_error": bool(result.get("isError"))})
    text = content_to_text(result)
    if result.get("isError"):
        return f"Tool error: {text or '(no details)'}"
    return text or "(empty result)"


async def admin_call(server_id: int, tool_name: str, args: dict) -> dict:
    """Admin 'try it' from the UI: runs any tool (enabled or not), no access check."""
    async def _run(conn):
        return await conn.call_tool(tool_name, args or {}, timeout=float(settings.mcp_tool_timeout_s))
    try:
        result = await _with_connection(server_id, _run)
    except AuthRequired as e:
        return {"ok": False, "text": f"Authentication failed (HTTP {e.status}). Reconnect the server."}
    except MCPError as e:
        return {"ok": False, "text": str(e)}
    except Exception as e:
        logger.warning(f"admin tool call failed: {e}", exc_info=True)
        return {"ok": False, "text": f"{type(e).__name__}: {e}"}
    return {"ok": not result.get("isError"), "text": content_to_text(result) or "(empty result)"}


def tool_schema(server_id: int, tool_name: str) -> Optional[dict]:
    row = _row(server_id)
    for t in _cached_tools(row):
        if t["name"] == tool_name:
            return t.get("inputSchema") or {}
    return None
