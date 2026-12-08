"""One realtime session on the VLM Run gateway.

The socket is ``WS /v1/ws``. The first message opens the session, on reply format
``v1alpha``. Every later message is one JPEG, PNG, WebP, or GIF, sent as raw bytes. The
server answers a ``realtime.delta.v1alpha`` item for that frame, or ``frame.dropped``
when the frame is too soon or the session is already busy.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, fields
from typing import Any

from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

_TEXT_LIMIT = 180


def sample_interval(vision_fps: float, max_fps: float) -> float:
    """Seconds between frames. The slower of the local cap and the session cap wins."""
    rate = vision_fps if max_fps <= 0 else min(vision_fps, max_fps)
    if rate <= 0:
        return 0.5
    return 1.0 / rate


@dataclass(frozen=True)
class RealtimeDeltaV1AlphaMessage:
    """One ``realtime.delta.v1alpha`` item: the model's reply to one frame, or speech it heard."""

    item_id: int
    content: dict[str, Any]
    """The payload, tagged by ``object``."""
    frame_id: int | None = None
    """The frame it read, from 0; none on speech."""
    latency_ms: float | None = None
    """The model's time for the frame."""
    frame_ts: float | None = None

    @classmethod
    def parse(cls, event: dict[str, Any]) -> RealtimeDeltaV1AlphaMessage:
        """The item in a ``realtime.delta.v1alpha`` event; fields this client does not read are left out."""
        return cls(**{f.name: event[f.name] for f in fields(cls) if f.name in event})

    @property
    def reply(self) -> dict[str, Any]:
        """The model's reply: a prompted model's object (``img.transcribe.json``) or text
        (``img.transcribe.text``), else the structured container (``img.pose.kpts``, ...) as it is."""
        match self.content:
            case {"object": "img.transcribe.json", "data": dict() as data}:
                return data
            case {"object": "img.transcribe.json", "data": data}:
                return {"value": data}
            case {"object": "img.transcribe.text", "text": text}:
                return {"text": text}
            case _:
                return self.content


def _refusal(event: dict[str, Any], default: str) -> str:
    """An ``error`` event's message, else its ``error_type``, else *default*."""
    match event:
        case {"message": str(message)} if message:
            return message
        case {"error_type": str(kind)} if kind:
            return kind
        case _:
            return default


def _trim(value: object) -> object:
    """Keep the data channel small. Masks and other pixel blobs stay on the gateway."""
    if isinstance(value, str):
        return value if len(value) <= _TEXT_LIMIT else f"<{len(value)} chars>"
    if isinstance(value, list):
        head = [_trim(item) for item in value[:24]]
        if len(value) > 24:
            head.append(f"<{len(value) - 24} more>")
        return head
    if isinstance(value, dict):
        return {str(key): _trim(item) for key, item in value.items()}
    return value


def observation(item: RealtimeDeltaV1AlphaMessage, *, model: str, latency_ms: float, keep: tuple[str, ...] = ()) -> dict[str, Any]:
    """The model's JSON for one frame, plus the timing the demo prints.

    Long strings are trimmed to keep the data channel small; ``keep`` names top-level
    fields (such as a SAM ``mask``) that are passed through whole, and a chat model's
    ``text`` (its answer) always is.
    """
    content = item.reply
    body = _trim(content)
    if not isinstance(body, dict):
        body = {"value": body}
    body.update({k: content[k] for k in (*keep, "text") if k in content})
    body["_vlmrun"] = {
        "model": model,
        "latency_ms": latency_ms,
        "gateway_ms": item.latency_ms,
        # The frame's number on the socket, from 1, as before items: frame_id counts from 0.
        "frame": None if item.frame_id is None else item.frame_id + 1,
    }
    return body


class GatewaySession:
    """A single open ``WS /v1/ws`` session."""

    def __init__(
        self,
        url: str,
        api_key: str,
        model: str,
        method: str = "",
        prompt: str = "",
        method_params: dict[str, Any] | None = None,
    ) -> None:
        self.url = url
        self.api_key = api_key
        self.model = model
        self.method = method
        self.prompt = prompt
        self.method_params = method_params or {}
        self.max_fps = 0.0
        self._ws: Any = None

    async def open(self) -> None:
        self._ws = await ws_connect(
            self.url,
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            max_size=8 * 1024 * 1024,
            open_timeout=30,
        )
        opening: dict[str, object] = {
            "type": "session.create",
            "version": "v1alpha",
            "model": self.model,
            "max_inflight": 1,
        }
        if self.method:
            opening["method"] = self.method
        if self.prompt:
            opening["prompt"] = self.prompt
        if self.method_params:
            opening["method_params"] = self.method_params
        await self._ws.send(json.dumps(opening))
        match json.loads(await self._ws.recv()):
            case {"type": "session.created", "max_fps": int() | float() as max_fps}:
                self.max_fps = float(max_fps)
            case {"type": "session.created"}:
                self.max_fps = 0.0
            case {"type": "error"} as event:
                raise RuntimeError(_refusal(event, "gateway refused the session"))
            case {"type": kind}:
                raise RuntimeError(f"expected session.created, got {kind}")
            case other:
                raise RuntimeError(f"expected session.created, got {other!r}")

    async def send_jpeg(self, jpeg: bytes, timeout: float = 5.0) -> RealtimeDeltaV1AlphaMessage | None:
        """Send one frame. ``None`` means the server dropped it.

        Raises ``TimeoutError`` when no reply arrives within ``timeout`` seconds; the
        session should then be closed, since a late reply would answer the wrong frame.
        """
        if self._ws is None:
            raise RuntimeError("session is not open")
        await self._ws.send(jpeg)
        try:
            raw = await asyncio.wait_for(self._ws.recv(), timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"no reply for the frame within {timeout:g}s") from None
        match json.loads(raw):
            case {"type": "realtime.delta.v1alpha"} as event:
                return RealtimeDeltaV1AlphaMessage.parse(event)
            case {"type": "frame.dropped"}:
                return None
            case {"type": "error"} as event:
                raise RuntimeError(_refusal(event, "frame failed"))
            case {"type": kind}:
                raise RuntimeError(f"expected realtime.delta.v1alpha, got {kind}")
            case other:
                raise RuntimeError(f"expected realtime.delta.v1alpha, got {other!r}")

    async def aclose(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is None:
            return
        try:
            await ws.send(json.dumps({"type": "session.close"}))
        except Exception:
            pass
        try:
            await ws.close()
        except Exception:
            pass


@dataclass(frozen=True)
class Ended:
    """The session is over: ``input.ended`` for a stream the gateway read, or the socket closed."""

    reason: str


class LiveSession:
    """A ``WS /v1/ws`` session that streams: frames, PCM audio or a media container go in as they come, and
    items come out on their own schedule (a model that hears answers speech and frames apart).

    ``source`` is the session's ``input``: ``None`` for frames and audio the client sends, ``{}`` for a media
    container the client pushes (every binary message is a chunk of it), or ``{"url": ...}`` for a stream the
    gateway reads.
    """

    def __init__(
        self,
        url: str,
        api_key: str,
        model: str,
        prompt: str = "",
        source: dict[str, Any] | None = None,
        audio_rate: int | None = None,
    ) -> None:
        self.url, self.api_key, self.model, self.prompt = url, api_key, model, prompt
        self.source, self.audio_rate = source, audio_rate
        self.max_fps = 0.0
        self._ws: Any = None

    async def open(self) -> None:
        self._ws = await ws_connect(
            self.url,
            additional_headers={"Authorization": f"Bearer {self.api_key}"},
            max_size=8 * 1024 * 1024,
            open_timeout=30,
        )
        opening: dict[str, object] = {"type": "session.create", "version": "v1alpha", "model": self.model}
        if self.prompt:
            opening["prompt"] = self.prompt
        if self.source is not None:
            opening["input"] = self.source
        if self.audio_rate is not None:
            opening["audio"] = {"sample_rate": self.audio_rate}
        await self._ws.send(json.dumps(opening))
        match json.loads(await self._ws.recv()):
            case {"type": "session.created", "max_fps": int() | float() as max_fps}:
                self.max_fps = float(max_fps)
            case {"type": "session.created"}:
                self.max_fps = 0.0
            case {"type": "error"} as event:
                raise RuntimeError(_refusal(event, "gateway refused the session"))
            case {"type": kind}:
                raise RuntimeError(f"expected session.created, got {kind}")
            case other:
                raise RuntimeError(f"expected session.created, got {other!r}")

    async def send_frame(self, image: bytes) -> None:
        """One JPEG, PNG, WebP or GIF; or, on a pushed container, its next chunk."""
        await self._ws.send(image)

    send_chunk = send_frame

    async def send_audio(self, pcm16: bytes, sample_rate: int) -> None:
        """Mono PCM16 for the model that hears, as ``input_audio_buffer.append``."""
        event = {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm16).decode(),
            "sample_rate": sample_rate,
        }
        await self._ws.send(json.dumps(event))

    async def items(self) -> AsyncIterator[RealtimeDeltaV1AlphaMessage | Ended]:
        """Each item as it arrives, then ``Ended`` once. A dropped frame is skipped; an error raises."""
        ws = self._ws
        try:
            async for raw in ws:
                match json.loads(raw):
                    case {"type": "realtime.delta.v1alpha"} as event:
                        yield RealtimeDeltaV1AlphaMessage.parse(event)
                    case {"type": "input.ended", "reason": str(reason)}:
                        yield Ended(reason)
                        return
                    case {"type": "error"} as event:
                        raise RuntimeError(_refusal(event, "the session failed"))
                    case _:
                        pass  # frame.dropped, session.stats: nothing to publish
        except ConnectionClosed as closed:
            yield Ended(closed.rcvd.reason if closed.rcvd else "closed")
            return
        # A clean close (1000) ends the loop without an exception: its reason says why (``expired``, ``ended``).
        yield Ended(ws.close_reason or "closed")

    async def aclose(self) -> None:
        ws, self._ws = self._ws, None
        if ws is None:
            return
        with contextlib.suppress(Exception):
            await ws.send(json.dumps({"type": "session.close"}))
        with contextlib.suppress(Exception):
            await ws.close()
