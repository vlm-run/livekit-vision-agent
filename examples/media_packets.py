"""Media packets: the room's camera and microphone re-encoded by ffmpeg into one low-bitrate MPEG-TS stream
(H.264 at about 1 Mbps, 720p, and AAC at 64 kb/s), pushed to VLM Run Live as it is written. The gateway demuxes and
decodes it, answers frames and transcribes the speech: one compressed stream on the wire, not a JPEG per frame and raw
PCM beside it.

    uv run examples/media_packets.py dev

Needs ``ffmpeg`` on the PATH. ``MEDIA_BITRATE`` (default ``1M``) and ``MEDIA_SIZE`` (``1280x720``) tune the encode.
"""

from __future__ import annotations

import asyncio
import os

from _room import GATEWAY_WS, api_key, publish, rgb, room_track
from gateway import LiveSession
from livekit import rtc
from livekit.agents import AutoSubscribe, JobContext, WorkerOptions, cli
from PIL import ImageOps

MODEL = "vlm-run/live-preview"
PROMPT = "Describe what is happening in one sentence."
BITRATE = os.environ.get("MEDIA_BITRATE", "1M")
WIDTH, HEIGHT = (int(n) for n in os.environ.get("MEDIA_SIZE", "1280x720").split("x"))
VIDEO_FPS = 10
RATE = 16000
READ = 64 * 1024


def ffmpeg_args(audio_fd: int | None) -> list[str]:
    """Raw RGB frames on stdin (and PCM16 on *audio_fd*), stamped as they arrive, out as MPEG-TS on stdout."""
    args = ["ffmpeg", "-loglevel", "error", "-fflags", "nobuffer"]
    args += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-use_wallclock_as_timestamps", "1"]
    args += ["-i", "pipe:0"]
    if audio_fd is not None:
        args += ["-f", "s16le", "-ar", str(RATE), "-ac", "1", "-use_wallclock_as_timestamps", "1"]
        args += ["-i", f"pipe:{audio_fd}"]
    # A keyframe a second and no lookahead: the gateway can start decoding soon and nothing waits on future frames.
    args += ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-pix_fmt", "yuv420p"]
    args += ["-b:v", BITRATE, "-maxrate", BITRATE, "-bufsize", BITRATE, "-g", str(VIDEO_FPS), "-fps_mode", "vfr"]
    if audio_fd is not None:
        args += ["-c:a", "aac", "-b:a", "64k"]
    return [*args, "-f", "mpegts", "-flush_packets", "1", "pipe:1"]


async def write_frames(track: rtc.Track, stdin: asyncio.StreamWriter) -> None:
    """The newest frame, padded to the encode size, ``VIDEO_FPS`` times a second."""
    latest: rtc.VideoFrame | None = None

    async def read() -> None:
        nonlocal latest
        async for event in rtc.VideoStream(track, capacity=1):
            latest = event.frame

    reader = asyncio.create_task(read())
    try:
        while True:
            if latest is not None:
                frame, latest = latest, None
                image = await asyncio.to_thread(lambda f=frame: ImageOps.pad(rgb(f), (WIDTH, HEIGHT)).tobytes())
                stdin.write(image)
                await stdin.drain()
            await asyncio.sleep(1 / VIDEO_FPS)
    finally:
        reader.cancel()


async def write_audio(track: rtc.Track, pipe: asyncio.WriteTransport) -> None:
    async for event in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
        pipe.write(bytes(event.frame.data))


async def push(session: LiveSession, stdout: asyncio.StreamReader) -> None:
    """ffmpeg's output, chunk by chunk, as the session's binary messages."""
    while chunk := await stdout.read(READ):
        await session.send_chunk(chunk)


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect(auto_subscribe=AutoSubscribe.SUBSCRIBE_ALL)
    video = await room_track(ctx.room, rtc.TrackKind.KIND_VIDEO)
    audio = await room_track(ctx.room, rtc.TrackKind.KIND_AUDIO, timeout=5)
    loop = asyncio.get_running_loop()
    # ffmpeg waits on every input, so the audio pipe is opened only when the room has a microphone.
    read_fd, write_fd = os.pipe() if audio is not None else (None, None)
    process = await asyncio.create_subprocess_exec(
        *ffmpeg_args(read_fd),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        pass_fds=() if read_fd is None else (read_fd,),
    )
    tasks = [asyncio.create_task(write_frames(video, process.stdin))]
    if read_fd is not None and write_fd is not None:
        os.close(read_fd)
        pipe, _ = await loop.connect_write_pipe(asyncio.Protocol, os.fdopen(write_fd, "wb", buffering=0))
        tasks.append(asyncio.create_task(write_audio(audio, pipe)))
    # input {} with no url: every binary message is a chunk of one container the client pushes.
    session = LiveSession(GATEWAY_WS, api_key(), MODEL, prompt=PROMPT, source={"fps": 2})
    await session.open()
    tasks.append(asyncio.create_task(push(session, process.stdout)))
    try:
        await publish(ctx.room, session)
    finally:
        for task in tasks:
            task.cancel()
        process.kill()
        await session.aclose()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
