"""``LiveSession``: what it sends on ``session.create``, frames, audio and chunks in, items out as they come."""

from __future__ import annotations

import base64
import json

from gateway import Ended, LiveSession, RealtimeDeltaV1AlphaMessage

SPEECH = {"object": "aud.transcribe.segments", "items": [{"text": " hello", "start_ts": 0.1, "end_ts": 0.4}]}


async def test_create_names_the_source_and_the_audio_rate(gateway):
    session = LiveSession(gateway.url, "k", "vlm-run/live-preview", prompt="Describe.", source={}, audio_rate=16000)
    await session.open()
    await session.aclose()
    assert gateway.creates[0] == {
        "type": "session.create",
        "version": "v1alpha",
        "model": "vlm-run/live-preview",
        "prompt": "Describe.",
        "input": {},
        "audio": {"sample_rate": 16000},
    }


async def test_frames_and_audio_go_in_and_items_come_out_as_they_arrive(gateway):
    async def answer(ws, frame, data):
        await ws.send(json.dumps({"type": "realtime.delta.v1alpha", "item_id": frame * 2 - 1, "content": SPEECH}))
        await ws.send(json.dumps({"type": "frame.dropped", "frame": frame}))
        await ws.send(
            json.dumps(
                {
                    "type": "realtime.delta.v1alpha",
                    "item_id": frame * 2,
                    "frame_id": frame - 1,
                    "content": {"object": "img.transcribe.text", "text": "A bakery."},
                }
            )
        )

    gateway.reply = answer
    session = LiveSession(gateway.url, "k", "vlm-run/live-preview", audio_rate=16000)
    await session.open()
    await session.send_audio(b"\x01\x00" * 4, 16000)
    await session.send_frame(b"jpeg")
    items = session.items()
    got = [await anext(items), await anext(items)]
    await session.aclose()

    assert got == [
        RealtimeDeltaV1AlphaMessage(item_id=1, content=SPEECH),
        RealtimeDeltaV1AlphaMessage(item_id=2, frame_id=0, content={"object": "img.transcribe.text", "text": "A bakery."}),
    ]
    (append,) = [e for e in gateway.events if e["type"] == "input_audio_buffer.append"]
    assert base64.b64decode(append["audio"]) == b"\x01\x00" * 4 and append["sample_rate"] == 16000
    assert gateway.frames == [b"jpeg"]


async def test_a_stream_the_gateway_read_ends_with_its_reason(gateway):
    async def end(ws, frame, data):
        await ws.send(json.dumps({"type": "input.ended", "session_id": "s1", "reason": "end_of_media"}))

    gateway.reply = end
    session = LiveSession(gateway.url, "k", "vlm-run/live-preview", source={"url": "https://example.com/a.m3u8"})
    await session.open()
    await session.send_chunk(b"ts")
    assert [item async for item in session.items()] == [Ended("end_of_media")]
    await session.aclose()


async def test_a_closed_socket_ends_the_items(gateway):
    async def hang_up(ws, frame, data):
        await ws.close(1000, "expired")

    gateway.reply = hang_up
    session = LiveSession(gateway.url, "k", "vlm-run/live-preview")
    await session.open()
    await session.send_frame(b"jpeg")
    assert [item async for item in session.items()] == [Ended("expired")]
    await session.aclose()
