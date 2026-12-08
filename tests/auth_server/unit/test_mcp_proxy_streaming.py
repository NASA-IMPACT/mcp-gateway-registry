"""Runtime tests for the MCP proxy hop's STREAMING path (_mcp_proxy_streaming).

Everything except a tools/list the filter must rewrite now leaves the gateway
chunk by chunk rather than being buffered to completion, which is what lets a
tool outrun an intermediary's idle timeout. The risk moves with it: the open
response outlives the handler, so the transport has to be closed on every exit
path, and only when this hop actually owns it. The egress path's client is
pooled and process-lived, and closing it would break every later request.
"""

import asyncio
import os

import httpx
import pytest

os.environ.setdefault("SECRET_KEY", "test-secret-key-that-is-definitely-long-enough-32b")

from fastapi import HTTPException  # noqa: E402

import auth_server.server as server_module  # noqa: E402

pytestmark = pytest.mark.unit


class _FakeRawResponse:
    def __init__(self, status_code, headers, chunks):
        self.status_code = status_code
        self.headers = headers
        self._chunks = chunks

    async def aiter_bytes(self, chunk_size=None):
        for chunk in self._chunks:
            yield chunk


class _FakeStreamCtx:
    def __init__(self, response, raise_on_enter=None):
        self._response = response
        self._raise = raise_on_enter
        self.exited = False

    async def __aenter__(self):
        if self._raise is not None:
            raise self._raise
        return self._response

    async def __aexit__(self, *a):
        self.exited = True
        return False


class _FakeProxyClient:
    def __init__(self, response=None, raise_on_enter=None):
        self._response = response
        self._raise = raise_on_enter
        self.closed = False
        self.ctx = None
        self.stream_kwargs = None

    def stream(self, method, url, **kw):
        self.stream_kwargs = kw
        self.ctx = _FakeStreamCtx(self._response, self._raise)
        return self.ctx

    @property
    def is_closed(self):
        return self.closed

    async def aclose(self):
        self.closed = True


async def _call(client, *, owns_client=True, proxy_timeout=30.0, max_body_bytes=1024, **kw):
    owned = {"handed_over": False}

    def _hand_over():
        owned["handed_over"] = True

    response = await server_module._mcp_proxy_streaming(
        proxy_client=client,
        upstream_url="https://upstream.example/mcp",
        request_body=b'{"method":"tools/call"}',
        forward_headers={},
        query_params={},
        proxy_timeout=proxy_timeout,
        max_body_bytes=max_body_bytes,
        egress_token_injected=kw.pop("egress_token_injected", False),
        server_name="demo",
        owns_client=owns_client,
        on_client_owned=_hand_over,
    )
    return response, owned


async def _drain(response):
    return b"".join([chunk async for chunk in response.body_iterator])


async def test_chunks_are_forwarded_in_order():
    chunks = [b": ping\n\n", b"event: message\n", b'data: {"ok":true}\n\n']
    client = _FakeProxyClient(
        _FakeRawResponse(200, {"content-type": "text/event-stream"}, chunks)
    )

    response, owned = await _call(client)

    assert owned["handed_over"] is True
    assert response.status_code == 200
    assert await _drain(response) == b"".join(chunks)


async def test_read_timeout_is_disabled_so_idle_gaps_do_not_trip():
    """The whole point of the path: an SSE upstream is idle between keep-alives."""
    client = _FakeProxyClient(_FakeRawResponse(200, {}, [b"x"]))

    await _call(client, proxy_timeout=300.0)

    timeout = client.stream_kwargs["timeout"]
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.read is None
    assert timeout.connect == 300.0


async def test_owned_client_is_closed_once_the_body_ends():
    client = _FakeProxyClient(_FakeRawResponse(200, {}, [b"a", b"b"]))

    response, _ = await _call(client, owns_client=True)
    await _drain(response)

    assert client.closed is True
    assert client.ctx.exited is True


async def test_pooled_client_survives_the_stream():
    """The egress hop's client is process-lived; closing it breaks later requests."""
    client = _FakeProxyClient(_FakeRawResponse(200, {}, [b"a"]))

    response, _ = await _call(client, owns_client=False)
    await _drain(response)

    assert client.closed is False
    assert client.ctx.exited is True


async def test_byte_cap_aborts_mid_body():
    client = _FakeProxyClient(_FakeRawResponse(200, {}, [b"a" * 8, b"b" * 8]))

    response, _ = await _call(client, max_body_bytes=10)

    with pytest.raises(HTTPException) as excinfo:
        await _drain(response)
    assert excinfo.value.status_code == 413
    assert client.closed is True


async def test_deadline_aborts_a_slow_upstream():
    async def _slow_chunks(chunk_size=None):
        yield b"a"
        await asyncio.sleep(0.3)
        yield b"b"

    response_obj = _FakeRawResponse(200, {}, [])
    response_obj.aiter_bytes = _slow_chunks
    client = _FakeProxyClient(response_obj)

    response, _ = await _call(client, proxy_timeout=0.1)

    with pytest.raises(TimeoutError):
        await _drain(response)
    assert client.closed is True


async def test_deadline_cuts_an_upstream_that_goes_silent():
    """The read timeout is off, so only the deadline can end a hung stream."""

    async def _hangs(chunk_size=None):
        yield b"a"
        await asyncio.sleep(30)

    response_obj = _FakeRawResponse(200, {}, [])
    response_obj.aiter_bytes = _hangs
    client = _FakeProxyClient(response_obj)

    response, _ = await _call(client, proxy_timeout=0.1)

    with pytest.raises(TimeoutError):
        await _drain(response)
    assert client.closed is True


async def test_session_header_is_forwarded_and_others_are_dropped():
    client = _FakeProxyClient(
        _FakeRawResponse(
            200,
            {"Mcp-Session-Id": "s-1", "Set-Cookie": "evil=1", "content-type": "application/json"},
            [b"{}"],
        )
    )

    response, _ = await _call(client)

    assert response.headers["Mcp-Session-Id"] == "s-1"
    assert "set-cookie" not in {k.lower() for k in response.headers}


async def test_injected_token_401_drops_the_upstream_challenge():
    client = _FakeProxyClient(
        _FakeRawResponse(401, {"WWW-Authenticate": 'Bearer realm="upstream"'}, [b"{}"])
    )

    response, _ = await _call(client, egress_token_injected=True)

    assert response.status_code == 401
    assert "www-authenticate" not in {k.lower() for k in response.headers}


async def test_failure_before_headers_leaves_the_client_to_the_caller():
    client = _FakeProxyClient(raise_on_enter=httpx.ConnectError("refused"))

    with pytest.raises(httpx.ConnectError):
        await _call(client)

    # The handler's finally still owns it, so this hop must not have closed it.
    assert client.closed is False


async def test_client_disconnect_closes_the_transport():
    async def _slow_chunks(chunk_size=None):
        yield b"a"
        await asyncio.sleep(10)
        yield b"b"

    response_obj = _FakeRawResponse(200, {}, [])
    response_obj.aiter_bytes = _slow_chunks
    client = _FakeProxyClient(response_obj)

    response, _ = await _call(client)
    iterator = response.body_iterator.__aiter__()
    assert await iterator.__anext__() == b"a"
    await iterator.aclose()

    assert client.closed is True
