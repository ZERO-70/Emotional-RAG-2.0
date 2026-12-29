"""MCP client transports for external servers added in the admin UI.

Three transports, one interface (`request` / `notify` / `close`):

  * StreamableHttpConnection - the current MCP HTTP transport: JSON-RPC POSTed
    to one URL, answered with JSON or an SSE stream. Keeps the Mcp-Session-Id
    and re-initializes once if the server forgets it (HTTP 404).
  * SseConnection - the older HTTP+SSE transport: a long GET stream that
    announces a POST endpoint, with every response arriving on the stream.
  * StdioConnection - a local process speaking newline-delimited JSON-RPC on
    stdin/stdout. The argv is built by the registry (sandboxed with bwrap).

Like notion_mcp, this avoids the `mcp` SDK: its starlette pin conflicts with
this app's fastapi. Only httpx (already a dependency) is used.

Errors the caller needs to tell apart:
  AuthRequired       - 401/403; carries the WWW-Authenticate header so the
                       caller can discover OAuth vs a plain token.
  TransportMismatch  - the URL doesn't speak this transport (try another).
  MCPError           - anything else (JSON-RPC error, timeout, bad response).
"""
from __future__ import annotations

import asyncio
import collections
import json
import logging
import os
import signal
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import urljoin

import httpx

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "emotional-rag", "version": "2.0"}

# How long one JSON-RPC request may take. Tool calls can be slow (a search, a
# page render), so they get the long one.
DEFAULT_TIMEOUT = 60.0
MAX_TOOL_PAGES = 20


# asyncio only keeps weak references to tasks; hold them until they finish.
_background: set = set()


def _spawn(coro) -> None:
    task = asyncio.create_task(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)


class MCPError(Exception):
    pass


class AuthRequired(MCPError):
    def __init__(self, status: int, www_authenticate: str = "", body: str = ""):
        super().__init__(f"HTTP {status}: authentication required")
        self.status = status
        self.www_authenticate = www_authenticate or ""
        self.body = body or ""


class TransportMismatch(MCPError):
    pass


def _clean_tool(t: Any) -> Optional[dict]:
    """Keep only well-formed tools, with fields of the types the rest of the
    code relies on. One malformed tool must not break a whole server."""
    if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"].strip():
        return None
    out = {"name": t["name"][:200]}
    for key in ("description", "title"):
        if isinstance(t.get(key), str):
            out[key] = t[key]
    out["inputSchema"] = t["inputSchema"] if isinstance(t.get("inputSchema"), dict) else {}
    ann = t.get("annotations")
    out["annotations"] = {k: v for k, v in ann.items() if isinstance(k, str)} if isinstance(ann, dict) else {}
    return out


def _rpc_error_text(err: Any) -> str:
    if isinstance(err, dict):
        msg = err.get("message") or ""
        code = err.get("code")
        return f"{msg} (code {code})" if code is not None else msg
    return str(err)


async def _iter_sse(lines) -> Any:
    """Yield (event, data) pairs from an async iterator of SSE lines."""
    event, data = "message", []
    async for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event = value or "message"
        elif field == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


def _answer_server_request(msg: dict) -> Optional[dict]:
    """Reply to a request the SERVER sends us mid-call. We advertise no client
    capabilities, so only ping and roots/list get a real answer."""
    if "method" not in msg or "id" not in msg:
        return None
    method = msg["method"]
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg["id"], "result": {}}
    if method == "roots/list":
        return {"jsonrpc": "2.0", "id": msg["id"], "result": {"roots": []}}
    return {"jsonrpc": "2.0", "id": msg["id"],
            "error": {"code": -32601, "message": f"Client does not support {method}"}}


def _origin(url) -> tuple:
    u = httpx.URL(str(url))
    return (u.scheme, u.host, u.port)


def _strip_cross_origin(base_url: str, cred_names: set):
    """httpx drops Authorization on a cross-origin redirect, but not custom
    API-key headers or the session id. This hook drops them too."""
    base = _origin(base_url)

    async def hook(request: httpx.Request) -> None:
        if _origin(request.url) != base:
            for name in list(cred_names) + ["authorization", "mcp-session-id"]:
                if name in request.headers:
                    del request.headers[name]
    return hook


class _Base:
    """Shared initialize / list_tools / call_tool on top of request()."""

    server_info: dict = {}
    instructions: str = ""
    negotiated_version: str = PROTOCOL_VERSION
    on_tools_changed: Optional[Callable[[], None]] = None

    async def request(self, method: str, params: Optional[dict] = None,
                      timeout: float = DEFAULT_TIMEOUT) -> dict:
        raise NotImplementedError

    async def notify(self, method: str, params: Optional[dict] = None) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        pass

    async def initialize(self, timeout: float = 30.0) -> dict:
        result = await self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": CLIENT_INFO,
        }, timeout=timeout)
        self.negotiated_version = result.get("protocolVersion") or PROTOCOL_VERSION
        self.server_info = result.get("serverInfo") or {}
        self.instructions = (result.get("instructions") or "").strip()
        await self.notify("notifications/initialized")
        return result

    async def list_tools(self, timeout: float = 30.0) -> list[dict]:
        tools: list[dict] = []
        cursor = None
        for _ in range(MAX_TOOL_PAGES):
            params = {"cursor": cursor} if cursor else {}
            result = await self.request("tools/list", params, timeout=timeout)
            tools.extend(t for t in (_clean_tool(x) for x in (result.get("tools") or [])) if t)
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    async def call_tool(self, name: str, arguments: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
        return await self.request("tools/call", {"name": name, "arguments": arguments or {}},
                                  timeout=timeout)

    def _handle_notification(self, msg: dict) -> None:
        if msg.get("method") == "notifications/tools/list_changed" and self.on_tools_changed:
            try:
                self.on_tools_changed()
            except Exception:
                logger.debug("on_tools_changed callback failed", exc_info=True)


# ---------------------------------------------------------------------------
# Streamable HTTP
# ---------------------------------------------------------------------------

class StreamableHttpConnection(_Base):
    persistent = True

    def __init__(self, url: str, headers_provider: Callable[[], Awaitable[dict]]):
        self.url = url
        self._headers_provider = headers_provider
        self._cred_names: set = set()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(DEFAULT_TIMEOUT, connect=10.0),
                                         follow_redirects=True,
                                         event_hooks={"request": [_strip_cross_origin(url, self._cred_names)]})
        self._session_id: Optional[str] = None
        self._initialized = False
        self._next_id = 0
        self._init_lock = asyncio.Lock()

    def _id(self) -> int:
        self._next_id += 1
        return self._next_id

    async def _headers(self) -> dict:
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        creds = await self._headers_provider() or {}
        self._cred_names.update(k.lower() for k in creds)
        h.update(creds)
        if self._session_id:
            h["Mcp-Session-Id"] = self._session_id
        if self._initialized:
            h["MCP-Protocol-Version"] = self.negotiated_version
        return h

    async def _post(self, body: dict, timeout: float, expect_id: Optional[int]) -> Optional[dict]:
        headers = await self._headers()
        req = self._client.build_request("POST", self.url, json=body, headers=headers,
                                         timeout=httpx.Timeout(timeout, connect=10.0))
        try:
            resp = await self._client.send(req, stream=True)
        except httpx.TimeoutException as e:
            raise MCPError(f"Timed out talking to {self.url}") from e
        except httpx.HTTPError as e:
            raise MCPError(f"Could not reach {self.url}: {e}") from e
        try:
            if resp.status_code in (401, 403):
                body_text = (await resp.aread()).decode("utf-8", "replace")[:500]
                raise AuthRequired(resp.status_code, resp.headers.get("www-authenticate", ""), body_text)
            if resp.status_code == 404 and self._session_id:
                raise _SessionExpired()
            if resp.status_code in (404, 405) and body.get("method") == "initialize":
                raise TransportMismatch(f"HTTP {resp.status_code} on POST")
            if resp.status_code == 202 or expect_id is None:
                await resp.aread()
                if resp.status_code >= 400:
                    raise MCPError(f"HTTP {resp.status_code} from server")
                return None
            if resp.status_code >= 400:
                text = (await resp.aread()).decode("utf-8", "replace")[:300]
                if body.get("method") == "initialize" and resp.status_code in (400, 406, 415):
                    raise TransportMismatch(f"HTTP {resp.status_code}: {text}")
                raise MCPError(f"HTTP {resp.status_code}: {text}")
            sid = resp.headers.get("mcp-session-id")
            if sid:
                self._session_id = sid
            ctype = resp.headers.get("content-type", "")
            if "text/event-stream" in ctype:
                return await self._read_sse(resp, expect_id, timeout)
            raw = await resp.aread()
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as e:
                if body.get("method") == "initialize":
                    raise TransportMismatch("Response was not JSON-RPC") from e
                raise MCPError(f"Bad JSON from server: {raw[:200]!r}") from e
            if isinstance(obj, list):  # batched response
                obj = next((o for o in obj if isinstance(o, dict) and o.get("id") == expect_id), {})
            if not isinstance(obj, dict) or ("result" not in obj and "error" not in obj):
                if body.get("method") == "initialize":
                    raise TransportMismatch("Response was not JSON-RPC")
                raise MCPError("Server returned no JSON-RPC result")
            return obj
        finally:
            await resp.aclose()

    async def _read_sse(self, resp: httpx.Response, expect_id: int, timeout: float) -> dict:
        async def _consume():
            async for _event, data in _iter_sse(resp.aiter_lines()):
                try:
                    msg = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("id") == expect_id and ("result" in msg or "error" in msg):
                    return msg
                if "method" in msg:
                    reply = _answer_server_request(msg)
                    if reply:
                        _spawn(self._send_reply(reply))
                    else:
                        self._handle_notification(msg)
            raise MCPError("Stream ended without a response")
        try:
            return await asyncio.wait_for(_consume(), timeout=timeout)
        except asyncio.TimeoutError as e:
            raise MCPError("Timed out waiting for the server's response") from e

    async def _send_reply(self, reply: dict) -> None:
        try:
            await self._post(reply, timeout=15.0, expect_id=None)
        except Exception:
            logger.debug("Failed to answer server request", exc_info=True)

    async def _ensure_init(self, timeout: float) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            self._session_id = None
            await _Base.initialize(self, timeout=timeout)
            self._initialized = True

    async def initialize(self, timeout: float = 30.0) -> dict:
        async with self._init_lock:
            self._session_id = None
            self._initialized = False
            result = await _Base.initialize(self, timeout=timeout)
            self._initialized = True
            return result

    async def _raw_request(self, method: str, params: Optional[dict], timeout: float) -> dict:
        rid = self._id()
        body = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            body["params"] = params
        obj = await self._post(body, timeout, rid)
        if obj is None:
            raise MCPError("Server returned no response")
        if "error" in obj:
            raise MCPError(f"{method} failed: {_rpc_error_text(obj['error'])}")
        return obj.get("result") or {}

    async def request(self, method: str, params: Optional[dict] = None,
                      timeout: float = DEFAULT_TIMEOUT) -> dict:
        if method == "initialize":
            return await self._raw_request(method, params, timeout)
        await self._ensure_init(timeout)
        try:
            return await self._raw_request(method, params, timeout)
        except _SessionExpired:
            # Server restarted or dropped the session: start a new one, once.
            self._initialized = False
            await self._ensure_init(timeout)
            return await self._raw_request(method, params, timeout)

    async def notify(self, method: str, params: Optional[dict] = None) -> None:
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        try:
            await self._post(body, 15.0, None)
        except (AuthRequired, TransportMismatch):
            raise
        except MCPError:
            logger.debug(f"Notification {method} not accepted", exc_info=True)

    def reset_session(self) -> None:
        self._initialized = False
        self._session_id = None

    async def close(self) -> None:
        if self._session_id:
            try:
                await self._client.delete(self.url, headers=await self._headers(), timeout=5.0)
            except Exception:
                pass
        await self._client.aclose()


class _SessionExpired(MCPError):
    pass


# ---------------------------------------------------------------------------
# Legacy HTTP + SSE (protocol 2024-11-05)
# ---------------------------------------------------------------------------

class SseConnection(_Base):
    """Opened per use: GET the stream, wait for the `endpoint` event, POST
    requests there and read responses off the stream."""
    persistent = False

    def __init__(self, url: str, headers_provider: Callable[[], Awaitable[dict]]):
        self.url = url
        self._headers_provider = headers_provider
        self._cred_names: set = set()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0),
                                         follow_redirects=True,
                                         event_hooks={"request": [_strip_cross_origin(url, self._cred_names)]})
        self._endpoint: Optional[str] = None
        self._reader: Optional[asyncio.Task] = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._resp: Optional[httpx.Response] = None
        self._connected = False

    async def connect(self, timeout: float = 20.0) -> None:
        headers = {"Accept": "text/event-stream"}
        creds = await self._headers_provider() or {}
        self._cred_names.update(k.lower() for k in creds)
        headers.update(creds)
        req = self._client.build_request("GET", self.url, headers=headers)
        try:
            self._resp = await self._client.send(req, stream=True)
        except httpx.HTTPError as e:
            raise MCPError(f"Could not reach {self.url}: {e}") from e
        if self._resp.status_code in (401, 403):
            body = (await self._resp.aread()).decode("utf-8", "replace")[:500]
            raise AuthRequired(self._resp.status_code, self._resp.headers.get("www-authenticate", ""), body)
        if self._resp.status_code >= 400 or "text/event-stream" not in self._resp.headers.get("content-type", ""):
            status = self._resp.status_code
            await self._resp.aclose()
            raise TransportMismatch(f"GET returned HTTP {status} without an event stream")
        endpoint_ready: asyncio.Future = asyncio.get_running_loop().create_future()
        self._reader = asyncio.create_task(self._read(endpoint_ready))
        try:
            self._endpoint = await asyncio.wait_for(endpoint_ready, timeout=timeout)
        except asyncio.TimeoutError as e:
            await self.close()
            raise TransportMismatch("Event stream never announced an endpoint") from e
        self._connected = True

    async def _read(self, endpoint_ready: asyncio.Future) -> None:
        try:
            async for event, data in _iter_sse(self._resp.aiter_lines()):
                if event == "endpoint":
                    if not endpoint_ready.done():
                        endpoint_ready.set_result(urljoin(self.url, data.strip()))
                    continue
                try:
                    msg = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "id" in msg and ("result" in msg or "error" in msg):
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        fut.set_result(msg)
                elif "method" in msg:
                    reply = _answer_server_request(msg)
                    if reply:
                        _spawn(self._post_quietly(reply))
                    else:
                        self._handle_notification(msg)
        except Exception as e:
            err = e
        else:
            err = MCPError("Event stream closed")
        if not endpoint_ready.done():
            endpoint_ready.set_exception(TransportMismatch(str(err)))
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(MCPError(f"Connection lost: {err}"))
        self._pending.clear()

    async def _post(self, body: dict) -> None:
        headers = {"Content-Type": "application/json"}
        creds = await self._headers_provider() or {}
        self._cred_names.update(k.lower() for k in creds)
        # The announced endpoint must stay on the server's own origin, or the
        # credentials would go wherever the stream points them.
        if _origin(self._endpoint) != _origin(self.url):
            creds = {}
        headers.update(creds)
        try:
            r = await self._client.post(self._endpoint, json=body, headers=headers, timeout=30.0)
        except httpx.HTTPError as e:
            raise MCPError(f"Could not reach {self._endpoint}: {e}") from e
        if r.status_code in (401, 403):
            raise AuthRequired(r.status_code, r.headers.get("www-authenticate", ""), r.text[:500])
        if r.status_code >= 400:
            raise MCPError(f"HTTP {r.status_code} posting to {self._endpoint}: {r.text[:200]}")

    async def _post_quietly(self, body: dict) -> None:
        try:
            await self._post(body)
        except Exception:
            logger.debug("Failed to answer server request", exc_info=True)

    async def request(self, method: str, params: Optional[dict] = None,
                      timeout: float = DEFAULT_TIMEOUT) -> dict:
        if not self._connected:
            await self.connect()
            if method != "initialize":
                await self.initialize()
        self._next_id += 1
        rid = self._next_id
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        body = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            body["params"] = params
        try:
            await self._post(body)
            msg = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as e:
            raise MCPError(f"Timed out waiting for {method}") from e
        finally:
            self._pending.pop(rid, None)
        if "error" in msg:
            raise MCPError(f"{method} failed: {_rpc_error_text(msg['error'])}")
        return msg.get("result") or {}

    async def notify(self, method: str, params: Optional[dict] = None) -> None:
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        await self._post(body)

    async def close(self) -> None:
        self._connected = False
        if self._reader:
            self._reader.cancel()
        if self._resp is not None:
            try:
                await self._resp.aclose()
            except Exception:
                pass
        await self._client.aclose()


# ---------------------------------------------------------------------------
# stdio
# ---------------------------------------------------------------------------

class StdioConnection(_Base):
    persistent = True

    def __init__(self, argv: list[str], env: dict[str, str], cwd: Optional[str] = None):
        self.argv = argv
        self.env = env
        self.cwd = cwd
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=60)
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._reader: Optional[asyncio.Task] = None
        self._err_reader: Optional[asyncio.Task] = None
        self._write_lock = asyncio.Lock()
        self._initialized = False
        self._start_lock = asyncio.Lock()
        self._closed = False

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def stderr_text(self) -> str:
        return "\n".join(self.stderr_tail)

    async def start(self) -> None:
        if self._closed:
            raise MCPError("Connection was closed")
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self.env,
                cwd=self.cwd,
                start_new_session=True,
                limit=32 * 1024 * 1024,
            )
        except FileNotFoundError as e:
            raise MCPError(f"Command not found: {self.argv[0]}") from e
        except OSError as e:
            raise MCPError(f"Could not start process: {e}") from e
        self._reader = asyncio.create_task(self._read_stdout())
        self._err_reader = asyncio.create_task(self._read_stderr())
        if self._closed:
            # close() ran while the process was being spawned.
            await self._kill()
            raise MCPError("Connection was closed")

    async def _read_stderr(self) -> None:
        try:
            while True:
                line = await self.proc.stderr.readline()
                if not line:
                    break
                self.stderr_tail.append(line.decode("utf-8", "replace").rstrip()[:500])
        except Exception:
            pass

    async def _read_stdout(self) -> None:
        err: Exception = MCPError("Process exited")
        try:
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    # Some servers print banners to stdout; keep them for debugging.
                    self.stderr_tail.append("[stdout] " + line.decode("utf-8", "replace")[:300])
                    continue
                if not isinstance(msg, dict):
                    continue
                if "id" in msg and ("result" in msg or "error" in msg) and "method" not in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut and not fut.done():
                        fut.set_result(msg)
                elif "method" in msg:
                    reply = _answer_server_request(msg)
                    if reply:
                        await self._write(reply)
                    else:
                        self._handle_notification(msg)
        except Exception as e:
            err = e
        if self.proc and self.proc.returncode is None:
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=2)
            except asyncio.TimeoutError:
                pass
        code = self.proc.returncode if self.proc else None
        tail = self.stderr_text()[-600:]
        msg = f"Process exited (code {code})" if code is not None else str(err)
        if tail:
            msg += f". Last output:\n{tail}"
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(MCPError(msg))
        self._pending.clear()

    async def _write(self, obj: dict) -> None:
        if not self.alive:
            raise MCPError("Process is not running")
        data = (json.dumps(obj) + "\n").encode()
        async with self._write_lock:
            try:
                self.proc.stdin.write(data)
                await self.proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as e:
                raise MCPError("Process closed its input") from e

    async def _ensure_started(self) -> None:
        if self.alive and self._initialized:
            return
        async with self._start_lock:
            if self.alive and self._initialized:
                return
            if not self.alive:
                self._initialized = False
                await self.start()
            if not self._initialized:
                # First start can include an npx download, so allow time.
                await _Base.initialize(self, timeout=180.0)
                self._initialized = True

    async def initialize(self, timeout: float = 180.0) -> dict:
        async with self._start_lock:
            if not self.alive:
                await self.start()
            result = await _Base.initialize(self, timeout=timeout)
            self._initialized = True
            return result

    async def _raw_request(self, method: str, params: Optional[dict], timeout: float) -> dict:
        self._next_id += 1
        rid = self._next_id
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        body = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            body["params"] = params
        try:
            await self._write(body)
            msg = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as e:
            raise MCPError(f"Timed out waiting for {method}") from e
        finally:
            self._pending.pop(rid, None)
        if "error" in msg:
            raise MCPError(f"{method} failed: {_rpc_error_text(msg['error'])}")
        return msg.get("result") or {}

    async def request(self, method: str, params: Optional[dict] = None,
                      timeout: float = DEFAULT_TIMEOUT) -> dict:
        if method != "initialize":
            await self._ensure_started()
        return await self._raw_request(method, params, timeout)

    async def notify(self, method: str, params: Optional[dict] = None) -> None:
        body = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            body["params"] = params
        await self._write(body)

    async def close(self) -> None:
        self._closed = True
        self._initialized = False
        await self._kill()
        # The reader that would have failed these on EOF was just cancelled.
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(MCPError("Connection was closed"))
        self._pending.clear()

    async def _kill(self) -> None:
        proc = self.proc
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.stdin.close()
        except Exception:
            pass
        # The process leads its own session (start_new_session), so signal the
        # whole group: npx -> node -> server would otherwise leave orphans.
        for sig, wait in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                await asyncio.wait_for(proc.wait(), timeout=wait)
                break
            except asyncio.TimeoutError:
                continue
        for t in (self._reader, self._err_reader):
            if t:
                t.cancel()


def content_to_text(result: dict) -> str:
    """Flatten a tools/call result into text for the model."""
    parts: list[str] = []
    for block in result.get("content") or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append(block.get("text", ""))
        elif kind in ("image", "audio"):
            parts.append(f"[{kind} returned ({block.get('mimeType', 'unknown type')}), not shown]")
        elif kind == "resource":
            res = block.get("resource") or {}
            if "text" in res:
                parts.append(res["text"])
            else:
                parts.append(f"[binary resource {res.get('uri', '')}]")
        elif kind == "resource_link":
            parts.append(f"[resource: {block.get('name') or ''} {block.get('uri', '')}]".strip())
        else:
            parts.append(json.dumps(block)[:2000])
    text = "\n".join(p for p in parts if p)
    if not text and result.get("structuredContent") is not None:
        text = json.dumps(result["structuredContent"])
    return text
