"""Latency + throughput benchmark for the streaming TTS service.

Drives a LONG, multi-sentence script over the WebSocket and measures the things
that actually matter for a real-time voice agent:

  - per-utterance TTFB  : ms from sending a sentence to its first audio byte
                          (this is the "did the agent start talking yet" number)
  - real-time factor    : audio_seconds / wall_seconds  (>1 = faster than real
                          time, i.e. it can keep up with a conversation)
  - inter-chunk jitter  : gap between successive audio chunks (smooth playback?)
  - concurrency         : run N sessions at once to size replica_concurrency /
                          max_replicas

The script sends one sentence per frame (exactly how a LiveKit agent feeds TTS)
and uses the server's {"type":"flushed"} marker to delimit utterances, so each
sentence is measured independently.

Run against the local mock (validates the harness + pipeline):

    TTS_ENGINE=mock python main.py
    python benchmark.py --concurrency 1
    python benchmark.py --concurrency 4        # throughput under load

Run against the deployed GPU service (the real numbers):

    python benchmark.py \
        --url wss://api.aws.us-east-1.cerebrium.ai/v4/<project>/voice-clone-tts/v1/tts/stream \
        --token "$CEREBRIUM_JWT" \
        --speaker-url https://example.com/voice.wav
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from dataclasses import dataclass, field

import websockets

SAMPLE_RATE = 24_000

LONG_TEXT = (
    "Hey, really glad you stopped by. Let me give you the quick tour of what I've "
    "been building. Most of my work lives at the intersection of voice and full-stack "
    "engineering. At my last role I shipped a production voice platform that ran at "
    "roughly one point two seconds of full-turn latency. That meant tuning every stage: "
    "speech to text, the language model, and the text to speech, all streaming in "
    "parallel. The hardest part was keeping it smooth under real traffic, with multiple "
    "tenants isolated from each other. I also love the agent side of things. I build "
    "tool-using agents that actually do work, not just chat. Booking calls, sending "
    "messages, pulling data, all triggered by natural conversation. On the front end I "
    "lean on Next.js and React, with a Python backend doing the heavy lifting. If any of "
    "this is interesting, the best next step is a quick call. I'd love to hear what you're "
    "working on and figure out if there's a fit. Either way, thanks for listening, and "
    "enjoy looking around."
)

# websockets renamed the header kwarg: extra_headers (<=13) -> additional_headers (>=14).
_HEADER_KW = (
    "additional_headers"
    if tuple(int(p) for p in websockets.__version__.split(".")[:2]) >= (14, 0)
    else "extra_headers"
)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round((p / 100) * (len(s) - 1)))))
    return s[k]


@dataclass
class Result:
    ttfbs_ms: list[float] = field(default_factory=list)  # per sentence
    chunk_gaps_ms: list[float] = field(default_factory=list)
    audio_bytes: int = 0
    sentences: int = 0
    wall_s: float = 0.0
    ok: bool = True
    error: str | None = None

    @property
    def audio_s(self) -> float:
        return self.audio_bytes / 2 / SAMPLE_RATE

    @property
    def rtf(self) -> float:
        return self.audio_s / self.wall_s if self.wall_s else float("nan")


def _connect(url: str, token: str | None):
    kwargs: dict = {"max_size": None}
    if token:
        kwargs[_HEADER_KW] = [("Authorization", f"Bearer {token}")]
    return websockets.connect(url, **kwargs)


async def run_session(
    url: str, token: str | None, speaker_url: str | None
) -> Result:
    res = Result()
    sentences = split_sentences(LONG_TEXT)
    started = time.perf_counter()
    try:
        async with _connect(url, token) as ws:
            for sent in sentences:
                frame: dict = {"text_chunk": sent}
                if speaker_url:
                    frame["speaker_reference_url"] = speaker_url
                t_send = time.perf_counter()
                await ws.send(json.dumps(frame))

                first: float | None = None
                last = t_send
                while True:
                    msg = await ws.recv()
                    if isinstance(msg, (bytes, bytearray)):
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        else:
                            res.chunk_gaps_ms.append((now - last) * 1000)
                        last = now
                        res.audio_bytes += len(msg)
                    else:
                        event = json.loads(msg)
                        if event.get("type") == "error":
                            raise RuntimeError(event.get("message"))
                        if event.get("type") == "flushed":
                            break
                if first is not None:
                    res.ttfbs_ms.append((first - t_send) * 1000)
                res.sentences += 1

            await ws.send(json.dumps({"eos": True}))
            try:
                async for msg in ws:
                    if not isinstance(msg, (bytes, bytearray)):
                        if json.loads(msg).get("type") == "done":
                            break
            except websockets.ConnectionClosed:
                pass
    except Exception as exc:  # noqa: BLE001
        res.ok = False
        res.error = str(exc)
    res.wall_s = time.perf_counter() - started
    return res


def report(results: list[Result], concurrency: int) -> None:
    ok = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]
    print("\n" + "=" * 60)
    print(f"  RESULTS  ({len(ok)}/{len(results)} sessions ok, concurrency={concurrency})")
    print("=" * 60)
    if failed:
        print(f"  FAILURES: {len(failed)} -> {failed[0].error}")
    if not ok:
        return

    all_ttfb = [t for r in ok for t in r.ttfbs_ms]
    all_gaps = [g for r in ok for g in r.chunk_gaps_ms]
    audio_s = sum(r.audio_s for r in ok)
    wall_s = max(r.wall_s for r in ok)  # wall-clock for the slowest concurrent session
    sentences = sum(r.sentences for r in ok)

    print(f"  sentences synthesized : {sentences}")
    print(f"  audio produced        : {audio_s:.1f}s")
    print(f"  wall clock (slowest)  : {wall_s:.2f}s")
    print(f"  real-time factor      : {audio_s / wall_s:.2f}x  (>1 keeps up with live speech)")
    print()
    print("  per-utterance TTFB (ms)   p50 / p95 / max:"
          f"  {pct(all_ttfb,50):.0f} / {pct(all_ttfb,95):.0f} / {max(all_ttfb):.0f}")
    if all_gaps:
        print("  inter-chunk gap   (ms)   p50 / p95 / max:"
              f"  {pct(all_gaps,50):.0f} / {pct(all_gaps,95):.0f} / {max(all_gaps):.0f}")
    if len(ok) > 1:
        per_rtf = [r.rtf for r in ok]
        print(f"  per-session RTF       : mean {statistics.mean(per_rtf):.2f}x, "
              f"min {min(per_rtf):.2f}x")
    print("=" * 60)
    target = 100
    grade = "PASS" if pct(all_ttfb, 95) < target else "SLOW"
    print(f"  TTFB p95 vs {target}ms target: {grade} ({pct(all_ttfb,95):.0f}ms)\n")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://localhost:8000/v1/tts/stream")
    parser.add_argument("--token", default=None)
    parser.add_argument("--speaker-url", default=None)
    parser.add_argument("--concurrency", type=int, default=1, help="parallel sessions")
    args = parser.parse_args()

    n_sent = len(split_sentences(LONG_TEXT))
    print(f"script: {n_sent} sentences, {len(LONG_TEXT)} chars | "
          f"{args.concurrency} concurrent session(s) -> {args.url}")

    results = await asyncio.gather(
        *(run_session(args.url, args.token, args.speaker_url) for _ in range(args.concurrency))
    )
    report(list(results), args.concurrency)


if __name__ == "__main__":
    asyncio.run(main())
