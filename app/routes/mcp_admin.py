"""/tools-admin: the page and API for adding external MCP servers.

Everything except the OAuth callback and the client metadata document sits
behind a password login (MCP_ADMIN_PASSWORD). The session is an HMAC-signed
cookie scoped to /tools-admin, HttpOnly and SameSite=Strict, and every
state-changing call must also send `X-Requested-With: mcp-admin`, which a
cross-site form can't. With the feature off or no password set, every
endpoint answers 503.

This page can start processes on the server (stdio MCP servers, sandboxed),
so keep the password strong.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import logging
import secrets
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from app.core.config import settings
from app.services import mcp_registry as reg

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tools-admin")

_STATIC = Path(__file__).resolve().parents[1] / "static" / "tools_admin"
_ASSETS = {"app.js": "application/javascript", "app.css": "text/css"}
_COOKIE = "mcp_admin"
_SESSION_TTL = 12 * 3600

# Failed logins per client address: (count, first failure time), plus a
# global count, so rotating addresses (or spoofed headers) can't buy
# unlimited guesses.
_failures: dict[str, tuple[int, float]] = {}
_MAX_FAILURES = 5
_MAX_GLOBAL_FAILURES = 30
_FAILURE_WINDOW = 15 * 60
_global_failures: list[float] = []


def _available() -> None:
    if not reg.is_enabled():
        raise HTTPException(status_code=503, detail="External MCP support is turned off (ENABLE_EXTERNAL_MCP).")
    if not settings.mcp_admin_password:
        raise HTTPException(status_code=503, detail="Set MCP_ADMIN_PASSWORD in .env to use this page.")


def _session_key() -> bytes:
    # Changing the password signs everyone out.
    return hmac.new(reg.secret_key_bytes(), settings.mcp_admin_password.encode(), hashlib.sha256).digest()


def _make_session() -> str:
    expires = int(time.time()) + _SESSION_TTL
    nonce = secrets.token_urlsafe(12)
    payload = f"{expires}.{nonce}"
    sig = hmac.new(_session_key(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _valid_session(value: Optional[str]) -> bool:
    if not value or value.count(".") != 2:
        return False
    expires, nonce, sig = value.split(".")
    expected = hmac.new(_session_key(), f"{expires}.{nonce}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return False
    try:
        return int(expires) > time.time()
    except ValueError:
        return False


def _client_ip(request: Request) -> str:
    """The real client. X-Real-IP is only believed from the local proxy
    (nginx sets it from $remote_addr); anyone else could just make it up."""
    peer = request.client.host if request.client else "?"
    if peer in ("127.0.0.1", "::1") and request.headers.get("x-real-ip"):
        return request.headers["x-real-ip"].strip()[:64]
    return peer


def _is_https(request: Request) -> bool:
    return request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"


def _auth(request: Request, mutating: bool = False) -> None:
    _available()
    if not _valid_session(request.cookies.get(_COOKIE)):
        raise HTTPException(status_code=401, detail="Sign in first")
    if mutating and request.headers.get("x-requested-with") != "mcp-admin":
        raise HTTPException(status_code=403, detail="Missing request header")


def _err(e: Exception):
    if isinstance(e, KeyError):
        raise HTTPException(status_code=404, detail="No such server")
    if isinstance(e, ValueError):
        raise HTTPException(status_code=400, detail=str(e))
    logger.error("tools-admin error", exc_info=True)
    raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

@router.get("", include_in_schema=False)
async def page_redirect():
    return RedirectResponse(url="/tools-admin/", status_code=307)


@router.get("/", include_in_schema=False)
async def page():
    _available()
    return FileResponse(_STATIC / "index.html", media_type="text/html",
                        headers={"Cache-Control": "no-store",
                                 "X-Frame-Options": "DENY",
                                 "Referrer-Policy": "no-referrer"})


@router.get("/assets/{name}", include_in_schema=False)
async def asset(name: str):
    _available()
    if name not in _ASSETS:
        raise HTTPException(status_code=404)
    return FileResponse(_STATIC / name, media_type=_ASSETS[name],
                        headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

class LoginBody(BaseModel):
    password: str


@router.post("/api/login")
async def login(body: LoginBody, request: Request):
    _available()
    ip = _client_ip(request)
    now = time.time()
    for k, (_c, f) in list(_failures.items()):
        if now - f > _FAILURE_WINDOW:
            _failures.pop(k, None)
    _global_failures[:] = [t for t in _global_failures if now - t <= _FAILURE_WINDOW]
    count, first = _failures.get(ip, (0, now))
    if count >= _MAX_FAILURES or len(_global_failures) >= _MAX_GLOBAL_FAILURES:
        raise HTTPException(status_code=429, detail="Too many attempts. Wait 15 minutes and try again.")
    if not hmac.compare_digest(body.password.encode(), settings.mcp_admin_password.encode()):
        _failures[ip] = (count + 1, first)
        _global_failures.append(now)
        logger.warning("tools-admin login failed", extra={"ip": ip})
        raise HTTPException(status_code=401, detail="Wrong password")
    _failures.pop(ip, None)
    resp = JSONResponse({"ok": True})
    resp.set_cookie(_COOKIE, _make_session(), max_age=_SESSION_TTL, path="/tools-admin",
                    httponly=True, samesite="strict", secure=_is_https(request))
    return resp


@router.post("/api/logout")
async def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(_COOKIE, path="/tools-admin")
    return resp


@router.get("/api/session")
async def session(request: Request):
    _available()
    return {"signed_in": _valid_session(request.cookies.get(_COOKIE))}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@router.get("/api/state")
async def state(request: Request):
    _auth(request)
    return {
        "servers": reg.list_servers(),
        "characters": reg.known_characters(),
        "redirect_uri": reg.redirect_uri() if settings.mcp_public_base_url else "",
        "public_base_url": settings.mcp_public_base_url,
        "sandbox": reg.sandbox_mode(),
        "network": reg.network_mode(),
        "sandbox_available": reg._sandbox_available(),
    }


class CreateBody(BaseModel):
    name: str
    kind: str = "remote"
    url: str = ""
    transport: str = "auto"
    command: Any = None
    env: Optional[dict] = None
    description: str = ""
    characters: Optional[list[str]] = None


@router.post("/api/servers")
async def create(body: CreateBody, request: Request):
    _auth(request, mutating=True)
    try:
        created = reg.create_server(body.name, body.kind, url=body.url, command=body.command,
                                    env=body.env, description=body.description,
                                    transport=body.transport)
        if body.characters is not None:
            reg.set_access(created["id"], body.characters)
        return await reg.detect(created["id"])
    except Exception as e:
        _err(e)


class UpdateBody(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    enabled: Optional[bool] = None
    url: Optional[str] = None
    transport: Optional[str] = None
    command: Any = None
    env: Optional[dict] = None


@router.patch("/api/servers/{server_id}")
async def update(server_id: int, body: UpdateBody, request: Request):
    _auth(request, mutating=True)
    try:
        server = await reg.update_server(server_id, **body.model_dump())
        if any(v is not None for v in (body.url, body.transport, body.command, body.env)):
            server = await reg.detect(server_id)
        return server
    except Exception as e:
        _err(e)


@router.delete("/api/servers/{server_id}")
async def delete(server_id: int, request: Request):
    _auth(request, mutating=True)
    try:
        await reg.delete_server(server_id)
        return {"deleted": True}
    except Exception as e:
        _err(e)


@router.post("/api/servers/{server_id}/detect")
async def redetect(server_id: int, request: Request):
    _auth(request, mutating=True)
    try:
        return await reg.detect(server_id)
    except Exception as e:
        _err(e)


@router.post("/api/servers/{server_id}/refresh")
async def refresh(server_id: int, request: Request):
    _auth(request, mutating=True)
    try:
        return await reg.refresh_tools(server_id)
    except Exception as e:
        _err(e)


class CredentialsBody(BaseModel):
    mode: str            # bearer | header | none
    token: str = ""
    header_name: str = ""


@router.post("/api/servers/{server_id}/credentials")
async def credentials(server_id: int, body: CredentialsBody, request: Request):
    _auth(request, mutating=True)
    try:
        return await reg.set_credentials(server_id, body.mode, body.token, body.header_name)
    except Exception as e:
        _err(e)


@router.post("/api/servers/{server_id}/disconnect")
async def disconnect(server_id: int, request: Request):
    _auth(request, mutating=True)
    try:
        return await reg.disconnect(server_id)
    except Exception as e:
        _err(e)


class OAuthStartBody(BaseModel):
    client_id: str = ""
    client_secret: str = ""


@router.post("/api/servers/{server_id}/oauth/start")
async def oauth_start(server_id: int, body: OAuthStartBody, request: Request):
    _auth(request, mutating=True)
    try:
        return await reg.start_oauth(server_id, body.client_id, body.client_secret)
    except Exception as e:
        _err(e)


class AccessBody(BaseModel):
    characters: list[str]


@router.put("/api/servers/{server_id}/access")
async def access(server_id: int, body: AccessBody, request: Request):
    _auth(request, mutating=True)
    if not reg.get_server(server_id):
        raise HTTPException(status_code=404, detail="No such server")
    return {"access": reg.set_access(server_id, body.characters)}


class ToolsBody(BaseModel):
    tools: dict[str, bool]


@router.put("/api/servers/{server_id}/tools")
async def tools(server_id: int, body: ToolsBody, request: Request):
    _auth(request, mutating=True)
    if not reg.get_server(server_id):
        raise HTTPException(status_code=404, detail="No such server")
    reg.set_tool_flags(server_id, body.tools)
    return reg.get_server(server_id)


@router.get("/api/servers/{server_id}/tools/{tool_name}/schema")
async def schema(server_id: int, tool_name: str, request: Request):
    _auth(request)
    s = reg.tool_schema(server_id, tool_name)
    if s is None:
        raise HTTPException(status_code=404, detail="No such tool")
    return {"schema": s}


class TryBody(BaseModel):
    tool: str
    arguments: dict = {}


@router.post("/api/servers/{server_id}/try")
async def try_tool(server_id: int, body: TryBody, request: Request):
    _auth(request, mutating=True)
    if not reg.get_server(server_id):
        raise HTTPException(status_code=404, detail="No such server")
    out = await reg.admin_call(server_id, body.tool, body.arguments)
    out["text"] = out["text"][:20000]
    return out


# ---------------------------------------------------------------------------
# OAuth (public: the provider redirects the browser here)
# ---------------------------------------------------------------------------

def _callback_page(ok: bool, title: str, message: str) -> HTMLResponse:
    payload = json.dumps({"type": "mcp-oauth", "ok": ok})
    body = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:32rem;margin:15vh auto;padding:0 16px;
color:#1f2328;background:#f6f5f2}}@media (prefers-color-scheme:dark){{body{{color:#e6e4df;background:#17171a}}a{{color:#9cc3ff}}}}
h1{{font-size:1.3rem}}</style></head><body><h1>{html.escape(title)}</h1><p>{html.escape(message)}</p>
<p><a href="/tools-admin/">Back to Tools admin</a></p>
<script>try{{if(window.opener){{window.opener.postMessage({payload},location.origin);setTimeout(function(){{window.close()}},1200)}}}}catch(e){{}}</script>
</body></html>"""
    return HTMLResponse(body, status_code=200 if ok else 400,
                        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})


@router.get("/oauth/callback", include_in_schema=False)
async def oauth_callback(request: Request, state: str = "", code: str = "",
                         error: str = "", error_description: str = ""):
    _available()
    if error:
        reg.fail_oauth(state)
        return _callback_page(False, "Sign-in cancelled",
                              f"The provider said: {error_description or error}. You can try again from the admin page.")
    if not code:
        return _callback_page(False, "Sign-in failed", "No authorization code came back.")
    try:
        server = await reg.finish_oauth(state, code)
    except ValueError as e:
        return _callback_page(False, "Sign-in failed", str(e))
    except Exception as e:
        logger.warning(f"OAuth callback failed: {e}")
        return _callback_page(False, "Sign-in failed", str(e)[:400])
    if server["status"] == reg.CONNECTED:
        return _callback_page(True, f"Connected to {server['name']}",
                              f"{len(server['tools'])} tools found. You can close this window.")
    return _callback_page(False, f"Signed in, but {server['name']} still isn't connected",
                          server["status_detail"] or server["status"])


@router.get("/oauth/client.json", include_in_schema=False)
async def client_metadata():
    _available()
    if not settings.mcp_public_base_url:
        raise HTTPException(status_code=404)
    return JSONResponse(reg.mcp_auth.client_metadata_document(
        reg.client_id_metadata_url(), reg.redirect_uri(), reg.CLIENT_NAME))
