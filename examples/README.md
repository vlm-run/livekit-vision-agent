# Examples

Four LiveKit agents, one for each way media reaches the VLM Run gateway's realtime socket (`WS /v1/ws`, reply
format `v1alpha`). Each joins a room, reads its source, and publishes the replies into the room: a frame's reply on the
`vision` topic, speech on `transcript`. The demo page shows both.

| Example | Model | Source | What goes to the gateway |
|---|---|---|---|
| [`image_only.py`](image_only.py) | `google/gemma4-e2b-it` | the room's camera (webcam or a clip) | one JPEG per frame, at most `VISION_FPS` a second |
| [`image_audio.py`](image_audio.py) | `vlm-run/live-preview` | the room's camera and microphone | JPEG frames, and the microphone as 16 kHz mono PCM16 in `input_audio_buffer.append` events (200 ms each) |
| [`media_packets.py`](media_packets.py) | `vlm-run/live-preview` | the room's camera and microphone | one MPEG-TS stream ffmpeg encodes from them (H.264 at about 1 Mbps, 720p, a keyframe a second; AAC at 64 kb/s), pushed chunk by chunk; the gateway demuxes and decodes it |
| [`bloomberg.py`](bloomberg.py) | `vlm-run/live-preview` | Bloomberg TV's public HLS | nothing: `input.url` names the stream and the gateway reads it |

`image_audio.py` and `media_packets.py` send the same camera and microphone two ways: as a JPEG per frame plus raw
PCM, or as one compressed stream. The second is a fraction of the bytes on the wire and keeps the audio and video in
step.

## Run one

The agents read `.env` (or `.env.local`) like the main one: `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
and `VLMRUN_API_KEY`. `media_packets.py` needs `ffmpeg` on the `PATH`.

```bash
uv run frontend/serve.py                  # the demo page on http://localhost:8080
uv run examples/image_audio.py dev        # or image_only, media_packets, bloomberg
```

Open the page and pick **Webcam** (allow the camera and microphone) or a clip. The browser only lets a page use the
camera on `https://` or `localhost`.

`dev` takes rooms LiveKit dispatches to any worker in the project, so stop other workers (or run with
`connect --room <name>`, the room the page names in its log) to be sure this one answers.

## Test them

`e2e/examples_test.py` publishes a clip with speech into a new room as a camera and a microphone, runs each example
with `connect --room`, and checks its `vision` and `transcript` streams:

```bash
uv run python e2e/examples_test.py            # all four, or name some: image_audio bloomberg
```
