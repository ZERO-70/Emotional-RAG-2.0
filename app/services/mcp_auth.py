"""Work out how an MCP server wants to be authenticated, and run OAuth.

`probe()` connects with whatever credentials we have and classifies the result:

  ok              - initialize + tools/list succeeded.
  oauth           - 401 and the server advertises OAuth (RFC 9728 protected
                    resource metadata -> RFC 8414 / OIDC authorization server
                    metadata). The UI shows a Connect button.
  token           - 401/403 with no OAuth advertised: it wants a token or API
                    key in a header. The UI asks for one.
  token_rejected  - we sent a token and the server still refused it.
  error           - unreachable, not an MCP endpoint, etc.

OAuth follows the MCP authorization spec: PKCE (S256), the `resource`
parameter (RFC 8707), and client registration by, in order, a stored client,
Dynamic Client Registration (RFC 7591), or a Client ID Metadata Document. When
none is possible the admin pastes a client id/secret.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urlencode, urlparse, urlunparse, parse_qsl

import httpx

from app.services.mcp_client import (
    AuthRequired, MCPError, SseConnection, StreamableHttpConnection, TransportMismatch,
)

logger = logging.getLogger(__name__)

HTTP_TIMEOUT = httpx.Timeout(15.0, connect=10.0)


@dataclass
class ProbeResult:
    kind: str                     # ok | oauth | token | token_rejected | error
    transport: Optional[str] = None   # http | sse
    tools: list = field(default_factory=list)
    server_info: dict = field(default_factory=dict)
    instructions: str = ""
    oauth: Optional[dict] = None  # discovery result when kind == oauth
    detail: str = ""


# ---------------------------------------------------------------------------
# WWW-Authenticate + discovery
# ---------------------------------------------------------------------------

_PARAM_RE = re.compile(r'([A-Za-z0-9_\-]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^\s,]+))')


def parse_www_authenticate(header: str) -> dict:
    """Return the Bearer challenge's params (resource_metadata, scope, error...)."""
    if not header:
        return {}
    out: dict = {}
    for m in _PARAM_RE.finditer(header):
        key = m.group(1).lower()
        val = m.group(2) if m.group(2) is not None else m.group(3)
        out.setdefault(key, val.replace('\\"', '"') if val else val)
    return out


def canonical_resource(url: str) -> str:
    """RFC 8707 resource identifier for the server: lowercase scheme and host,
    no fragment, no trailing slash on the path."""
    p = urlparse(url)
    path = p.path.rstrip("/") if p.path not in ("", "/") else ""
    return urlunparse((p.scheme.lower(), p.netloc.lower(), path, "", p.query, ""))


def _origin(url: str) -> str:
    p = urlparse(url)
    return f"{p.scheme}://{p.netloc}"


async def _get_json(client: httpx.AsyncClient, url: str) -> Optional[dict]:
    try:
        r = await client.get(url, headers={"Accept": "application/json",
                                           "MCP-Protocol-Version": "2025-06-18"})
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        obj = r.json()
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _well_known_urls(base: str, suffixes: list[str], include_path_suffix_form: bool) -> list[str]:
    p = urlparse(base)
    origin = f"{p.scheme}://{p.netloc}"
    path = p.path.rstrip("/")
    urls = []
    for s in suffixes:
        if path:
            urls.append(f"{origin}/.well-known/{s}{path}")
    if path and include_path_suffix_form:
        urls.append(f"{origin}{path}/.well-known/openid-configuration")
    for s in suffixes:
        urls.append(f"{origin}/.well-known/{s}")
    # de-dupe keeping order
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def safe_endpoint(url: Any) -> bool:
    """An OAuth endpoint we'll send a browser or a secret to: https, or plain
    http only on this machine. Anything else (javascript:, data:, http to a
    remote host) is refused: the authorize URL is opened in the admin's
    browser, so a hostile server could otherwise run script on the admin page."""
    if not isinstance(url, str):
        return False
    p = urlparse(url)
    if p.scheme == "https" and p.netloc:
        return True
    return p.scheme == "http" and (p.hostname or "") in _LOCAL_HOSTS


async def fetch_auth_server_metadata(client: httpx.AsyncClient, issuer: str) -> Optional[dict]:
    for url in _well_known_urls(issuer, ["oauth-authorization-server", "openid-configuration"], True):
        meta = await _get_json(client, url)
        if not (meta and meta.get("authorization_endpoint") and meta.get("token_endpoint")):
            continue
        # RFC 8414 3.3: the document must be for the issuer we asked about,
        # not another tenant's (or a fallback location's) metadata.
        if meta.get("issuer") and meta["issuer"].rstrip("/") != issuer.rstrip("/"):
            continue
        if not (safe_endpoint(meta["authorization_endpoint"]) and safe_endpoint(meta["token_endpoint"])):
            logger.warning(f"Ignoring OAuth metadata at {url}: endpoints aren't https")
            continue
        if meta.get("registration_endpoint") and not safe_endpoint(meta["registration_endpoint"]):
            meta = {k: v for k, v in meta.items() if k != "registration_endpoint"}
        return meta
    return None


async def discover_oauth(server_url: str, www_authenticate: str) -> Optional[dict]:
    """Find the authorization server for an MCP server that returned 401.
    Returns None when the server gives no sign of OAuth (so it wants a token)."""
    params = parse_www_authenticate(www_authenticate)
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True) as client:
        prm = None
        candidates = []
        if params.get("resource_metadata"):
            candidates.append(params["resource_metadata"])
        candidates += _well_known_urls(server_url, ["oauth-protected-resource"], False)
        for url in candidates:
            meta = await _get_json(client, url)
            if meta and meta.get("authorization_servers"):
                prm = meta
                break

        if prm:
            issuer = prm["authorization_servers"][0]
        else:
            # Pre-2025-06 servers: the MCP server's own origin is the
            # authorization server. Only count it if it really publishes metadata.
            issuer = _origin(server_url)
        asm = await fetch_auth_server_metadata(client, issuer)
        if asm and not prm and not asm.get("registration_endpoint"):
            # Legacy servers relied on dynamic registration. Without it, metadata
            # at the origin more likely belongs to something else on the host,
            # and the server just wants a token.
            asm = None
        if not asm:
            if prm:
                logger.warning(f"MCP {server_url}: protected-resource metadata names {issuer} "
                               "but its authorization-server metadata could not be read")
            return None

    scope = params.get("scope") or ""
    if not scope and prm and prm.get("scopes_supported"):
        scope = " ".join(prm["scopes_supported"])
    keep = ("issuer", "authorization_endpoint", "token_endpoint", "registration_endpoint",
            "code_challenge_methods_supported", "token_endpoint_auth_methods_supported",
            "scopes_supported", "client_id_metadata_document_supported", "revocation_endpoint")
    return {
        "issuer": asm.get("issuer") or issuer,
        "metadata": {k: asm[k] for k in keep if k in asm},
        "resource": (prm or {}).get("resource") or canonical_resource(server_url),
        "scope": scope,
        "resource_name": (prm or {}).get("resource_name", ""),
    }


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

async def _try(conn) -> ProbeResult:
    try:
        await conn.initialize(timeout=20.0)
        tools = await conn.list_tools(timeout=30.0)
        return ProbeResult(kind="ok", tools=tools, server_info=conn.server_info,
                           instructions=conn.instructions)
    finally:
        await conn.close()


async def _classify_auth(url: str, err: AuthRequired, sent_credentials: bool) -> ProbeResult:
    oauth = None
    try:
        oauth = await discover_oauth(url, err.www_authenticate)
    except Exception as e:
        logger.warning(f"OAuth discovery for {url} failed: {e}")
    params = parse_www_authenticate(err.www_authenticate)
    if oauth:
        detail = "This server signs in with OAuth."
        if sent_credentials:
            detail = ("The saved sign-in was refused"
                      + (f" ({params.get('error_description') or params.get('error')})" if params.get("error") else "")
                      + ". Connect again.")
        return ProbeResult(kind="oauth", oauth=oauth, detail=detail)
    if sent_credentials:
        why = params.get("error_description") or params.get("error") or err.body[:200]
        return ProbeResult(kind="token_rejected",
                           detail=f"The server refused the token (HTTP {err.status}). {why}".strip())
    return ProbeResult(kind="token",
                       detail=f"The server needs a token or API key (HTTP {err.status}).")


async def probe(url: str, headers_provider: Callable[[], Awaitable[dict]],
                sent_credentials: bool, transport: str = "auto") -> ProbeResult:
    """Classify how a remote server wants to be reached. `transport` may be
    'http', 'sse' or 'auto' (try Streamable HTTP, then legacy SSE)."""
    order = ["http", "sse"] if transport == "auto" else [transport]
    mismatch = ""
    for t in order:
        conn = (StreamableHttpConnection(url, headers_provider) if t == "http"
                else SseConnection(url, headers_provider))
        try:
            result = await _try(conn)
            result.transport = t
            return result
        except AuthRequired as e:
            result = await _classify_auth(url, e, sent_credentials)
            result.transport = t
            return result
        except TransportMismatch as e:
            mismatch = str(e)
            continue
        except MCPError as e:
            if t == "http" and transport == "auto" and "Could not reach" not in str(e):
                mismatch = str(e)
                continue
            return ProbeResult(kind="error", transport=t, detail=str(e))
        except Exception as e:
            logger.warning(f"Probe of {url} failed", exc_info=True)
            return ProbeResult(kind="error", transport=t, detail=f"{type(e).__name__}: {e}")
    return ProbeResult(kind="error",
                       detail=f"This URL doesn't look like an MCP server ({mismatch}). "
                              "Check it's the full endpoint URL, often ending in /mcp or /sse.")


# ---------------------------------------------------------------------------
# OAuth: registration, authorize URL, token exchange, refresh
# ---------------------------------------------------------------------------

def pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


class OAuthError(Exception):
    pass


async def register_client(meta: dict, redirect_uri: str, client_name: str) -> dict:
    """RFC 7591 dynamic registration as a public client (PKCE, no secret)."""
    body = {
        "client_name": client_name,
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=False) as client:
        r = await client.post(meta["registration_endpoint"], json=body,
                              headers={"Accept": "application/json"})
    if r.status_code not in (200, 201):
        raise OAuthError(f"Client registration was refused (HTTP {r.status_code}): {r.text[:300]}")
    reg = r.json()
    if not reg.get("client_id"):
        raise OAuthError("Client registration returned no client_id")
    return {
        "client_id": reg["client_id"],
        "client_secret": reg.get("client_secret") or "",
        "token_endpoint_auth_method": reg.get("token_endpoint_auth_method")
        or ("client_secret_basic" if reg.get("client_secret") else "none"),
        "registered_redirect_uri": redirect_uri,
        "source": "dcr",
    }


def build_authorize_url(meta: dict, client_id: str, redirect_uri: str, state: str,
                        challenge: str, scope: str, resource: str) -> str:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "resource": resource,
    }
    if scope:
        params["scope"] = scope
    endpoint = meta["authorization_endpoint"]
    if not safe_endpoint(endpoint):
        raise OAuthError("The server's sign-in address isn't https, so it was refused.")
    p = urlparse(endpoint)
    existing = dict(parse_qsl(p.query))
    existing.update(params)
    return urlunparse(p._replace(query=urlencode(existing)))


def _client_auth(client: dict, meta: dict, form: dict) -> tuple[dict, Optional[tuple]]:
    secret = client.get("client_secret") or ""
    if not secret:
        form["client_id"] = client["client_id"]
        return form, None
    method = client.get("token_endpoint_auth_method") or ""
    supported = meta.get("token_endpoint_auth_methods_supported") or []
    if method not in ("client_secret_basic", "client_secret_post"):
        method = "client_secret_basic" if (not supported or "client_secret_basic" in supported) \
            else "client_secret_post"
    if method == "client_secret_post":
        form["client_id"] = client["client_id"]
        form["client_secret"] = secret
        return form, None
    return form, (client["client_id"], secret)


async def _token_request(meta: dict, client: dict, form: dict) -> dict:
    form, basic = _client_auth(client, meta, dict(form))
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=False) as http:
        r = await http.post(meta["token_endpoint"], data=form, auth=basic,
                            headers={"Accept": "application/json"})
    try:
        data = r.json()
    except ValueError:
        data = dict(parse_qsl(r.text))  # some providers answer form-encoded
    if r.status_code >= 400 or "error" in data or not data.get("access_token"):
        why = data.get("error_description") or data.get("error") or r.text[:300]
        raise OAuthError(f"Token request failed (HTTP {r.status_code}): {why}")
    out = {
        "access_token": data["access_token"],
        "token_type": data.get("token_type", "Bearer"),
        "refresh_token": data.get("refresh_token") or "",
        "scope": data.get("scope") or "",
        "expires_at": 0.0,
    }
    try:
        if data.get("expires_in"):
            out["expires_at"] = time.time() + float(data["expires_in"])
    except (TypeError, ValueError):
        pass
    return out


async def exchange_code(meta: dict, client: dict, code: str, verifier: str,
                        redirect_uri: str, resource: str) -> dict:
    return await _token_request(meta, client, {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": verifier,
        "resource": resource,
    })


async def refresh(meta: dict, client: dict, refresh_token: str, resource: str) -> dict:
    tokens = await _token_request(meta, client, {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "resource": resource,
    })
    if not tokens["refresh_token"]:
        tokens["refresh_token"] = refresh_token  # provider kept the old one valid
    return tokens


def client_metadata_document(client_id_url: str, redirect_uri: str, client_name: str) -> dict:
    """Client ID Metadata Document: lets servers that support it skip DCR."""
    return {
        "client_id": client_id_url,
        "client_name": client_name,
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
    }


def summarize_tokens(tokens: Optional[dict]) -> dict[str, Any]:
    if not tokens:
        return {}
    return {"has_refresh_token": bool(tokens.get("refresh_token")),
            "expires_at": tokens.get("expires_at") or 0, "scope": tokens.get("scope", "")}
