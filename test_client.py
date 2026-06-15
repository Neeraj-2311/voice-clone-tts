"""Local verification client — simulates a LiveKit agent feeding the TTS service.

It opens a WebSocket to the running service, streams a sentence as individual
token frames (exercising the streaming path), collects the binary PCM chunks as
they arrive, prints the time-to-first-byte, and writes ``output_cloned.wav``.

Run against the MOCK service (no GPU) to verify the pipeline:

    TTS_ENGINE=mock python main.py       # terminal 1
    python test_client.py                # terminal 2

Against the real GPU deployment, pass the wss URL + JWT and a reference clip:

    python test_client.py \
        --url wss://api.aws.us-east-1.cerebrium.ai/v4/<project>/voice-clone-tts/v1/tts/stream \
        --token "$CEREBRIUM_JWT" \
        --speaker-url https://example.com/neeraj_10s.wav
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave

import websockets

SAMPLE_RATE = 24_000
SENTENCE = "Hey, this is a streaming voice clone test running over web sockets."

# websockets renamed the header kwarg: extra_headers (<=13) -> additional_headers (>=14).
_HEADER_KW = (
    "additional_headers"
    if tuple(int(p) for p in websockets.__version__.split(".")[:2]) >= (14, 0)
    else "extra_headers"
)


def _connect(url: str, token: str | None):
    kwargs: dict = {"max_size": None}
    if token:
        kwargs[_HEADER_KW] = [("Authorization", f"Bearer {token}")]
    return websockets.connect(url, **kwargs)


async def synthesize(url: str, token: str | None, speaker_url: str | None) -> bytes:
    pcm = bytearray()
    first_byte_at: float | None = None
    started = time.perf_counter()

    async with _connect(url, token) as ws:
        # Stream the sentence as separate "token" frames, like an LLM would.
        for token_str in (SENTENCE.split(" ")):
            frame = {"text_chunk": token_str + " "}
            if speaker_url:
                frame["speaker_reference_url"] = speaker_url
            await ws.send(json.dumps(frame))
        await ws.send(json.dumps({"eos": True}))

        try:
            async for message in ws:
                if isinstance(message, bytes):
                    if first_byte_at is None:
                        first_byte_at = time.perf_counter()
                        print(f"TTFB: {(first_byte_at - started) * 1000:.0f} ms")
                    pcm.extend(message)
                else:
                    event = json.loads(message)
                    if event.get("type") == "error":
                        raise RuntimeError(f"server error: {event.get('message')}")
                    if event.get("type") == "done":  # end of stream
                        break
                    # {"type":"flushed"} marks the end of each utterance.
        except websockets.ConnectionClosed:
            pass  # server closed after sending everything; audio already buffered
    return bytes(pcm)


def write_wav(path: str, pcm: bytes) -> None:
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # s16le
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://localhost:8000/v1/tts/stream")
    parser.add_argument("--token", default=None)
    parser.add_argument("--speaker-url", default=None)
    parser.add_argument("--out", default="output_cloned.wav")
    args = parser.parse_args()

    pcm = await synthesize(args.url, args.token, args.speaker_url)
    if not pcm:
        raise SystemExit("FAIL: no audio received")
    write_wav(args.out, pcm)
    seconds = len(pcm) / 2 / SAMPLE_RATE
    print(f"OK: wrote {args.out} ({len(pcm)} bytes, {seconds:.2f}s of audio)")


if __name__ == "__main__":
    asyncio.run(main())
