"""
Strict validation of HTTP/1.1 chunked framing in ``HTTPResponse``.

The streaming path (``read_chunked`` / ``stream``) used to discard the two
bytes following each chunk's data without checking that they were CRLF, and
accepted chunk-size lines terminated by a bare LF or cut short at EOF. A
corrupted separator could therefore desynchronize the parser and be mistaken
for the end of the body.

These tests drive the parser through both an in-memory ``BytesIO`` raw file
(the style used by ``test_response.py``) and a real in-memory
:func:`socket.socketpair` (a memory fake socket with the stdlib buffered
``makefile("rb")`` reader), for whole-chunk and one-byte reads.
"""

from __future__ import annotations

import contextlib
import http.client as httplib
import socket
import typing
import zlib
from collections.abc import Iterator
from io import BytesIO

import pytest

from urllib3.exceptions import InvalidChunkLength, ProtocolError
from urllib3.response import _MAX_CHUNK_LINE_LENGTH, HTTPResponse

# ``4\r\nWiki\r\n0\r\n\r\n`` -- a well-formed chunked body containing "Wiki".
WIKI_FRAME = bytes.fromhex("340d0a57696b690d0a300d0a0d0a")
# The same frame with the CRLF after "Wiki" replaced by the bytes "XX".
WIKI_BAD_SEPARATOR_FRAME = bytes.fromhex("340d0a57696b695858300d0a0d0a")

READ_MODES = ("read_chunked", "read_chunked_1", "stream", "stream_1")
BACKENDS = ("bytesio", "socketpair")


class _DummySocket:
    """Stand-in for a socket whose ``makefile`` is unused (``r.fp`` is set)."""

    def makefile(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        return None


class _RecordingConnection:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


@contextlib.contextmanager
def chunked_response(
    payload: bytes,
    *,
    backend: str = "bytesio",
    headers: dict[str, str] | None = None,
    connection: _RecordingConnection | None = None,
) -> Iterator[tuple[HTTPResponse, httplib.HTTPResponse, typing.Any]]:
    """Build a urllib3 ``HTTPResponse`` around a memory-backed chunked frame.

    Yields ``(urllib3_response, httplib_response, raw_reader)`` where
    ``raw_reader`` is the file-like object the chunk parser reads from
    (a ``BytesIO`` for the ``bytesio`` backend or the socket's buffered
    makefile reader for the ``socketpair`` backend).
    """
    raw_reader: typing.Any = None
    server: socket.socket | None = None
    client: socket.socket | None = None
    r: httplib.HTTPResponse | None = None
    resp: HTTPResponse | None = None
    try:
        if backend == "bytesio":
            raw_reader = BytesIO(payload)
            r = httplib.HTTPResponse(_DummySocket(), method="GET")  # type: ignore[arg-type]
            r.fp = raw_reader
        elif backend == "socketpair":
            server, client = socket.socketpair()
            server.sendall(payload)
            server.close()
            server = None
            # The httplib constructor creates the buffered makefile reader.
            r = httplib.HTTPResponse(client, method="GET")
            raw_reader = r.fp
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown backend: {backend}")

        r.chunked = True
        r.chunk_left = None
        resp = HTTPResponse(
            r,
            preload_content=False,
            headers=headers or {"transfer-encoding": "chunked"},
            original_response=r,
            connection=connection,  # type: ignore[arg-type]
        )
        yield resp, r, raw_reader
    finally:
        if resp is not None:
            with contextlib.suppress(Exception):
                resp.close()
        if r is not None:
            with contextlib.suppress(Exception):
                r.close()
        for sock in (client, server):
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()
        if isinstance(raw_reader, BytesIO):
            raw_reader.close()


def consume(
    resp: HTTPResponse, mode: str, *, decode_content: bool | None = None
) -> bytes:
    if mode == "read_chunked":
        return b"".join(resp.read_chunked(decode_content=decode_content))
    if mode == "read_chunked_1":
        return b"".join(resp.read_chunked(1, decode_content=decode_content))
    if mode == "stream":
        return b"".join(resp.stream(decode_content=decode_content))
    if mode == "stream_1":
        return b"".join(resp.stream(1, decode_content=decode_content))
    raise AssertionError(f"unknown read mode: {mode}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", READ_MODES)
def test_exact_wiki_fixture_is_accepted(backend: str, mode: str) -> None:
    with chunked_response(WIKI_FRAME, backend=backend) as (resp, r, reader):
        assert consume(resp, mode) == b"Wiki"
        assert resp.closed
        assert r.isclosed()
        assert reader.closed


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", READ_MODES)
def test_exact_wiki_bad_separator_is_rejected(backend: str, mode: str) -> None:
    conn = _RecordingConnection()
    with chunked_response(
        WIKI_BAD_SEPARATOR_FRAME, backend=backend, connection=conn
    ) as (resp, r, reader):
        with pytest.raises(ProtocolError, match="CRLF"):
            consume(resp, mode)

        # The framed response, its raw reader and the owning connection must
        # all be closed so the socket/connection cannot be reused in an
        # undefined protocol state.
        assert resp.closed
        assert r.isclosed()
        assert reader.closed
        assert conn.closed


# Malformed frames must all surface as ProtocolError with the response closed.
MALFORMED_FRAMES = [
    # Chunk-size line truncated mid-token at EOF (no line ending at all).
    pytest.param(b"4", id="truncated-size-line-eof"),
    # Chunk-size line ends with a bare CR instead of CRLF.
    pytest.param(b"4\r", id="truncated-size-line-cr"),
    # Chunk-size line terminated by an isolated LF.
    pytest.param(b"4\nWiki\n0\n\n", id="bare-lf-size-line"),
    # The CRLF after the first chunk's data is an isolated LF followed by '0'.
    pytest.param(b"4\r\nWiki\n0\r\n\r\n", id="bare-lf-data-separator"),
    # The exact task fixture: Wiki's CRLF replaced by "XX".
    pytest.param(WIKI_BAD_SEPARATOR_FRAME, id="wrong-two-bytes-xx"),
    # Two LF bytes where the chunk terminator should be CRLF.
    pytest.param(b"4\r\nWiki\n\n0\r\n\r\n", id="wrong-two-bytes-lf-lf"),
    # CR followed by 'X' (not LF).
    pytest.param(b"4\r\nWiki\rX0\r\n\r\n", id="wrong-two-bytes-cr-x"),
    # Two spaces where the chunk terminator should be CRLF.
    pytest.param(b"4\r\nWiki  0\r\n\r\n", id="wrong-two-bytes-spaces"),
    # Only the CR of the post-data CRLF arrived before EOF.
    pytest.param(b"4\r\nWiki\r", id="truncated-data-terminator-cr"),
    # No post-data terminator bytes at all before EOF.
    pytest.param(b"4\r\nWiki", id="truncated-data-terminator-empty"),
    # Declared chunk length exceeds the data actually present.
    pytest.param(b"9\r\nWiki\r\n", id="truncated-chunk-data"),
    # A chunk-size line longer than the bounded limit with no newline.
    pytest.param(b"f" * (_MAX_CHUNK_LINE_LENGTH + 16), id="overlong-size-line"),
]


@pytest.mark.parametrize("frame", MALFORMED_FRAMES)
@pytest.mark.parametrize("mode", ("read_chunked", "read_chunked_1", "stream"))
def test_malformed_frames_are_rejected(frame: bytes, mode: str) -> None:
    with chunked_response(frame) as (resp, r, reader):
        with pytest.raises(ProtocolError):
            consume(resp, mode)
        assert resp.closed
        assert r.isclosed()
        assert reader.closed


def test_overlong_size_line_has_dedicated_message() -> None:
    frame = b"f" * (_MAX_CHUNK_LINE_LENGTH + 16)
    with chunked_response(frame) as (resp, _r, _reader):
        with pytest.raises(ProtocolError, match="chunk size line exceeded maximum"):
            consume(resp, "read_chunked")
        assert resp.closed


# Well-formed framing that must keep working: extensions, last chunk and
# trailers, including the lenient EOF-only end of the trailer section.
VALID_FRAMES = [
    pytest.param(WIKI_FRAME, b"Wiki", id="exact-wiki"),
    pytest.param(
        b"4;foo=bar\r\nWiki\r\n0;baz=qux\r\nX-Trailer: yes\r\n\r\n",
        b"Wiki",
        id="extensions-and-trailers",
    ),
    pytest.param(
        b'4;ext="a; b"\r\nWiki\r\n0\r\nX-Trailer: v\r\n\r\n',
        b"Wiki",
        id="quoted-extension",
    ),
    pytest.param(
        b"2;x=1\r\nWi\r\n2;y=2\r\nki\r\n0\r\n\r\n",
        b"Wiki",
        id="multiple-chunks-with-extensions",
    ),
    pytest.param(
        b"2\r\nWi\r\n2\r\nki\r\n0\r\n\r\n", b"Wiki", id="multiple-plain-chunks"
    ),
    pytest.param(b"0\r\n\r\n", b"", id="zero-chunk"),
    pytest.param(b"0;ext=abc\r\n\r\n", b"", id="zero-chunk-with-extension"),
    pytest.param(b"0\r\nX-Trailer: value\r\n\r\n", b"", id="zero-chunk-with-trailer"),
    pytest.param(b"3\r\nfoo\r\n0\r\n", b"foo", id="missing-final-blank-line-tolerated"),
    # A larger body read one byte at a time across several chunk boundaries.
    # Chunk lengths are hexadecimal: 0xa == 10 and 0x5 == 5.
    pytest.param(
        b"a\r\n0123456789\r\n5\r\nabcde\r\n0\r\n\r\n",
        b"0123456789abcde",
        id="larger-body-mixed-chunks",
    ),
]


@pytest.mark.parametrize("frame,expected", VALID_FRAMES)
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode", READ_MODES)
def test_valid_framing_still_parses(
    frame: bytes, expected: bytes, backend: str, mode: str
) -> None:
    with chunked_response(frame, backend=backend) as (resp, r, reader):
        assert consume(resp, mode) == expected
        assert resp.closed
        assert r.isclosed()
        assert reader.closed


def test_bytes_already_yielded_before_bad_frame_are_not_lost_or_duplicated() -> None:
    # Two good bytes in the first chunk, then a second chunk whose data is
    # complete but whose CRLF separator is corrupted. Driving the generator
    # one byte at a time must deliver the earlier bytes exactly once before
    # the protocol error aborts the response.
    frame = b"2\r\nWi\r\n2\r\nkiXX0\r\n\r\n"
    with chunked_response(frame) as (resp, _r, _reader):
        gen = resp.read_chunked(1)
        delivered: list[bytes] = []
        for _ in range(3):
            delivered.append(next(gen))
        assert delivered == [b"W", b"i", b"k"]
        with pytest.raises(ProtocolError, match="CRLF"):
            next(gen)
        assert resp.closed


@pytest.mark.parametrize("mode", ("read_chunked", "stream"))
def test_gzip_chunked_body_still_decodes_with_strict_framing(mode: str) -> None:
    body = b"Wiki" * 32
    compress = zlib.compressobj(6, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
    compressed = compress.compress(body) + compress.flush()
    frame = f"{len(compressed):X}\r\n".encode() + compressed + b"\r\n0\r\n\r\n"
    headers = {"transfer-encoding": "chunked", "content-encoding": "gzip"}
    with chunked_response(frame, headers=headers) as (resp, _r, _reader):
        decoded = consume(resp, mode, decode_content=True)
        assert decoded == body
        assert resp.closed


def test_early_invalid_length_still_uses_invalid_chunk_length_diagnostic() -> None:
    # The pre-existing contract for a syntactically invalid chunk-size token
    # (proper CRLF) must keep raising the wrapped InvalidChunkLength with the
    # raw length line attached.
    frame = b"ZZZ\r\nWiki\r\n0\r\n\r\n"
    with chunked_response(frame) as (resp, _r, _reader):
        with pytest.raises(ProtocolError) as ctx:
            consume(resp, "read_chunked")
        original = ctx.value.args[1]
        assert isinstance(original, InvalidChunkLength)
        assert original.length == b"ZZZ\r\n"
        assert resp.closed
