"""Image only: the room's camera as JPEG frames to Gemma 4 E2B, which answers the prompt for each.

    uv run examples/image_only.py dev

The demo page's Webcam tile (or any clip) publishes the camera. Replies go out on the ``vision`` topic.
"""

from __future__ import annotations

import asyncio

from _room import GATEWAY_WS, api_key, publish, room_track, send_frames
from gateway import LiveSession
from livekit import rtc
from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli

MODEL = "google/gemma4-e2b-it"
PROMPT = "Describe the frame in one sentence."


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect(auto_subscribe=AutoSubscribe.VIDEO_ONLY)
    video = await room_track(ctx.room, rtc.TrackKind.KIND_VIDEO)
    session = LiveSession(GATEWAY_WS, api_key(), MODEL, prompt=PROMPT)
    await session.open()
    sender = asyncio.create_task(send_frames(session, video))
    try:
        await publish(ctx.room, session)
    finally:
        sender.cancel()
        await session.aclose()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
