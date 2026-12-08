"""Image + audio: the room's camera as JPEG frames and its microphone as 16 kHz PCM to VLM Run Live, which answers
each frame and transcribes the speech as it is heard.

    uv run examples/image_audio.py dev

Frame replies go out on the ``vision`` topic, speech on ``transcript``.
"""

from __future__ import annotations

import asyncio

from _room import GATEWAY_WS, api_key, publish, room_track, send_frames
from gateway import LiveSession
from livekit import rtc
from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli

MODEL = "vlm-run/live-preview"
PROMPT = "Describe what is happening in one sentence."
RATE = 16000
CHUNK = RATE * 2 // 5  # 200 ms of mono PCM16 per append


async def send_audio(session: LiveSession, track: rtc.Track) -> None:
    """The track as mono PCM16 at ``RATE``, in ``CHUNK``-sized appends."""
    pending = bytearray()
    async for event in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
        pending += bytes(event.frame.data)
        if len(pending) >= CHUNK:
            await session.send_audio(bytes(pending), RATE)
            pending.clear()


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect(auto_subscribe=AutoSubscribe.SUBSCRIBE_ALL)
    video = await room_track(ctx.room, rtc.TrackKind.KIND_VIDEO)
    audio = await room_track(ctx.room, rtc.TrackKind.KIND_AUDIO, timeout=5)
    session = LiveSession(GATEWAY_WS, api_key(), MODEL, prompt=PROMPT, audio_rate=RATE)
    await session.open()
    senders = [asyncio.create_task(send_frames(session, video))]
    if audio is not None:
        senders.append(asyncio.create_task(send_audio(session, audio)))
    try:
        await publish(ctx.room, session)
    finally:
        for task in senders:
            task.cancel()
        await session.aclose()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
