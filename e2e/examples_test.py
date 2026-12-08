"""Each example against a real room and the live gateway: a clip with speech is published as a camera and a
microphone, the example joins with ``connect --room``, and its ``vision`` and ``transcript`` streams are read back.
Needs LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET and VLMRUN_API_KEY; skipped (exit 0) when any is missing.

    uv run python e2e/examples_test.py [image_only image_audio media_packets bloomberg]
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from livekit import api, rtc

load_dotenv(".env.local")
load_dotenv()

REQUIRED = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "VLMRUN_API_KEY")
if missing := [name for name in REQUIRED if not os.environ.get(name)]:
    print(f"skipped: {', '.join(missing)} not set")
    sys.exit(0)

ROOT = Path(__file__).resolve().parents[1]
CLIP = "https://storage.googleapis.com/vlm-data-public-prod/hub/examples/video.agent/bakery.mp4"
W, H, FPS, RATE = 640, 360, 10, 48000
RUN_S = 60
# example: (needs the clip in the room, expects speech)
EXAMPLES = {
    "image_only": (True, False),
    "image_audio": (True, True),
    "media_packets": (True, True),
    "bloomberg": (False, True),
}


def token(identity: str, room: str) -> str:
    grant = api.VideoGrants(room_join=True, room=room)
    return (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(identity)
        .with_grants(grant)
        .to_jwt()
    )


async def play(room: rtc.Room) -> None:
    """The clip as a camera and a microphone, in real time, looped."""
    video = rtc.VideoSource(W, H)
    audio = rtc.AudioSource(RATE, 1)
    await room.local_participant.publish_track(
        rtc.LocalVideoTrack.create_video_track("camera", video),
        rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA),
    )
    await room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("mic", audio),
        rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
    )
    decode = ["ffmpeg", "-loglevel", "error", "-stream_loop", "-1", "-re", "-i", CLIP]
    frames = await asyncio.create_subprocess_exec(
        *decode, "-vf", f"scale={W}:{H},fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgba", "-",
        stdout=asyncio.subprocess.PIPE,
    )
    sound = await asyncio.create_subprocess_exec(
        *decode, "-vn", "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-", stdout=asyncio.subprocess.PIPE
    )

    async def pump_video() -> None:
        while data := await frames.stdout.readexactly(W * H * 4):
            video.capture_frame(rtc.VideoFrame(W, H, rtc.VideoBufferType.RGBA, data))

    async def pump_audio() -> None:
        samples = RATE // 100  # 10 ms
        while data := await sound.stdout.readexactly(samples * 2):
            await audio.capture_frame(rtc.AudioFrame(data, RATE, 1, samples))

    try:
        await asyncio.gather(pump_video(), pump_audio())
    finally:
        frames.kill()
        sound.kill()


async def run(example: str) -> bool:
    with_clip, wants_speech = EXAMPLES[example]
    room_name = f"lva-ex-{example}-{uuid.uuid4().hex[:6]}"
    viewer = rtc.Room()
    vision: list[str] = []
    transcript: list[str] = []
    tasks: set[asyncio.Task] = set()

    def collect(into: list[str]):
        def on_text(reader: rtc.TextStreamReader, _identity: str) -> None:
            async def read() -> None:  # chunk by chunk: the transcript is one stream for the session
                async for chunk in reader:
                    into.append(chunk)

            task = asyncio.create_task(read())
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        return on_text

    viewer.register_text_stream_handler("vision", collect(vision))
    viewer.register_text_stream_handler("transcript", collect(transcript))
    await viewer.connect(os.environ["LIVEKIT_URL"], token("viewer", room_name))
    player = asyncio.create_task(play(viewer)) if with_clip else None
    log = open(f"/tmp/example-{example}.log", "wb")  # noqa: SIM115  # closed with the agent
    agent = subprocess.Popen(
        [sys.executable, f"examples/{example}.py", "connect", "--room", room_name],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    started = time.monotonic()
    try:
        while time.monotonic() - started < RUN_S and not (vision and (transcript or not wants_speech)):
            await asyncio.sleep(1)
        await asyncio.sleep(10)  # a few more of each
    finally:
        agent.terminate()
        try:
            agent.wait(10)
        except subprocess.TimeoutExpired:
            agent.kill()
        log.close()
        if player is not None:
            player.cancel()
        await viewer.disconnect()
    heard = "".join(transcript)[-160:]
    ok = bool(vision) and (bool(transcript) or not wants_speech)
    print(f"{'PASS' if ok else 'FAIL'} {example}: {len(vision)} vision, {len(transcript)} transcript")
    if vision:
        print(f"    last vision: {vision[-1][:200]}")
    if heard:
        print(f"    heard: …{heard}")
    return ok


async def main() -> int:
    names = sys.argv[1:] or list(EXAMPLES)
    results = [await run(name) for name in names]
    print(f"{sum(results)}/{len(results)} examples passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
