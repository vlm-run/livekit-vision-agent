"""A stream the gateway reads: Bloomberg TV's public HLS to VLM Run Live, which answers frames and transcribes the
anchors. The agent uploads nothing; it publishes the replies into the room.

    uv run examples/bloomberg.py dev

``STREAM_URL`` reads another stream or file (http(s) on a public host).
"""

from __future__ import annotations

import os

from _room import GATEWAY_WS, api_key, publish
from gateway import LiveSession
from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli

MODEL = "vlm-run/live-preview"
PROMPT = "What is on screen? One sentence."
STREAM_URL = os.environ.get("STREAM_URL", "https://www.bloomberg.com/media-manifest/streams/us.m3u8")


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect(auto_subscribe=AutoSubscribe.SUBSCRIBE_NONE)
    # read latest: a live stream keeps the replies near the live edge, skipping frames the model fell behind on.
    session = LiveSession(GATEWAY_WS, api_key(), MODEL, prompt=PROMPT, source={"url": STREAM_URL, "read": "latest"})
    await session.open()
    try:
        await publish(ctx.room, session)
    finally:
        await session.aclose()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
