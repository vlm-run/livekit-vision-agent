"""What the examples share: the room's tracks, JPEG frames, and items published back into the room.

Frame replies go out on the ``vision`` topic, as the main agent's do; speech on ``transcript``.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from livekit import rtc
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gateway import Ended, LiveSession, observation  # noqa: E402

load_dotenv(".env.local")
load_dotenv()

GATEWAY_WS = os.environ.get("VLMRUN_GATEWAY_WS", "wss://gateway.vlm.run/v1/ws")
VISION_FPS = float(os.environ.get("VISION_FPS", "2"))


def api_key() -> str:
    if key := os.environ.get("VLMRUN_API_KEY"):
        return key
    raise RuntimeError("VLMRUN_API_KEY is not set")


async def room_track(room: rtc.Room, kind: rtc.TrackKind.ValueType, timeout: float | None = None) -> rtc.Track | None:
    """The first subscribed track of *kind*: one already there, else the next to arrive; ``None`` after *timeout*."""
    for participant in room.remote_participants.values():
        for publication in participant.track_publications.values():
            if publication.track is not None and publication.track.kind == kind:
                return publication.track
    found: asyncio.Future[rtc.Track] = asyncio.get_running_loop().create_future()

    def on_track(track: rtc.Track, *_: object) -> None:
        if track.kind == kind and not found.done():
            found.set_result(track)

    room.on("track_subscribed", on_track)
    try:
        return await asyncio.wait_for(found, timeout)
    except asyncio.TimeoutError:  # the builtin TimeoutError only from Python 3.11
        return None
    finally:
        room.off("track_subscribed", on_track)


def rgb(frame: rtc.VideoFrame) -> Image.Image:
    return Image.frombytes("RGB", (frame.width, frame.height), bytes(frame.convert(rtc.VideoBufferType.RGB24).data))


def jpeg(image: Image.Image, max_width: int = 960) -> bytes:
    if image.width > max_width:
        image = image.resize((max_width, round(image.height * max_width / image.width)))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=80)
    return out.getvalue()


async def send_frames(session: LiveSession, track: rtc.Track) -> None:
    """The newest frame of *track* as a JPEG, at most ``VISION_FPS`` (and the session's ``max_fps``) a second."""
    latest: rtc.VideoFrame | None = None

    async def read() -> None:
        nonlocal latest
        async for event in rtc.VideoStream(track, capacity=1):
            latest = event.frame

    reader = asyncio.create_task(read())
    rate = min(VISION_FPS, session.max_fps) if session.max_fps else VISION_FPS
    try:
        while True:
            if latest is not None:
                frame, latest = latest, None
                await session.send_frame(await asyncio.to_thread(lambda f=frame: jpeg(rgb(f))))
            await asyncio.sleep(1 / rate)
    finally:
        reader.cancel()


async def publish(room: rtc.Room, session: LiveSession) -> str:
    """Each item into the room as it arrives; the reason the session ended.

    Speech goes into one text stream for the session, chunk by chunk, so it reads in the order it was said (separate
    streams can be read back out of order). A frame's reply is a whole JSON document, one stream each.
    """
    transcript: rtc.TextStreamWriter | None = None
    try:
        async for item in session.items():
            if isinstance(item, Ended):
                return item.reason
            match item.content:
                case {"object": "aud.transcribe.segments", "items": list(pieces)}:
                    if transcript is None:
                        transcript = await room.local_participant.stream_text(topic="transcript")
                    await transcript.write("".join(str(piece["text"]) for piece in pieces))
                case _:
                    body = observation(item, model=session.model, latency_ms=item.latency_ms or 0.0)
                    await room.local_participant.send_text(json.dumps(body), topic="vision")
        return "closed"
    finally:
        if transcript is not None:
            await transcript.aclose()
