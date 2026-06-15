"""TTS engine adapters.

The whole service talks to a tiny interface (``TTSEngine``) so the model is
swappable. Pick one with ``TTS_ENGINE`` (see ``load_engine``):

- ``MockTTSEngine``   (``TTS_ENGINE=mock``)   : no GPU, no deps, any OS. Emits a
  tone per chunk so the WebSocket pipeline can be verified locally and in CI.
- ``SystemTTSEngine`` (``TTS_ENGINE=system``) : real OS voice, no GPU, any OS
  (macOS ``say``; Windows/Linux ``pyttsx3``). Real words for local testing.
- ``XTTSEngine``      (``TTS_ENGINE=xtts``)    : real, open-weight zero-shot voice
  cloning + chunk streaming via XTTS-v2 (Coqui). Loaded once, kept warm on a GPU.

Swap in another model (Chatterbox, Orpheus, or a hosted API like Smallest.ai's
Lightning) by writing a new ``TTSEngine`` and returning it from ``load_engine``.

Every engine yields **raw PCM**: signed 16-bit little-endian, mono, at
``sample_rate`` Hz (24 kHz). That's exactly what LiveKit's AudioEmitter and a
WAV file both want, so there's no transcoding anywhere in the hot path.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from collections.abc import AsyncIterator
from typing import Optional

import httpx
import numpy as np

logger = logging.getLogger("tts-engine")

SAMPLE_RATE = 24_000
NUM_CHANNELS = 1
# Cap reference-clip downloads so a bad URL can't blow up the GPU box.
_MAX_REF_BYTES = 8 * 1024 * 1024


def float_to_pcm16(wav: np.ndarray) -> bytes:
    """float32 waveform in [-1, 1] -> PCM s16le bytes."""
    wav = np.asarray(wav, dtype=np.float32)
    wav = np.clip(wav, -1.0, 1.0)
    return (wav * 32767.0).astype("<i2").tobytes()


def _stereo_to_mono(pcm: bytes) -> bytes:
    """Average L/R of interleaved s16le stereo down to mono."""
    a = np.frombuffer(pcm, dtype="<i2").astype(np.float32).reshape(-1, 2)
    return a.mean(axis=1).astype("<i2").tobytes()


def _resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of mono s16le PCM. Good enough for the local
    system voice (the real quality bar is the XTTS GPU path)."""
    if src_rate == dst_rate or not pcm:
        return pcm
    a = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    n_dst = max(1, round(len(a) * dst_rate / src_rate))
    xs = np.linspace(0.0, 1.0, num=len(a), endpoint=False)
    xd = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    out = np.interp(xd, xs, a)
    return np.clip(out, -32768, 32767).astype("<i2").tobytes()


async def download_reference(url: str) -> bytes:
    """Fetch a public wav/mp3 reference clip for zero-shot cloning."""
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            buf = bytearray()
            async for piece in resp.aiter_bytes():
                buf.extend(piece)
                if len(buf) > _MAX_REF_BYTES:
                    raise ValueError("reference clip too large")
            return bytes(buf)


class TTSEngine(abc.ABC):
    sample_rate: int = SAMPLE_RATE
    num_channels: int = NUM_CHANNELS

    @abc.abstractmethod
    def synthesize(
        self, text: str, speaker_reference_url: Optional[str]
    ) -> AsyncIterator[bytes]:
        """Yield PCM s16le chunks for ``text`` as they come off the engine."""
        raise NotImplementedError

    async def warmup(self) -> None:
        """Run one tiny synthesis so the first real request isn't cold."""
        async for _ in self.synthesize("Ready.", None):
            pass

    async def aclose(self) -> None:  # pragma: no cover - nothing to close by default
        pass


# --------------------------------------------------------------------------- #
# Mock engine (no GPU) — verifies the streaming pipeline end to end.
# --------------------------------------------------------------------------- #
class MockTTSEngine(TTSEngine):
    """Emits a 220 Hz tone, ~60 ms of audio per spoken character, in 40 ms
    chunks with small sleeps, mimicking a streaming GPU engine. Ignores the
    speaker reference (there's no model to condition)."""

    _CHUNK_MS = 40

    async def synthesize(
        self, text: str, speaker_reference_url: Optional[str]
    ) -> AsyncIterator[bytes]:
        total_samples = max(
            int(self.sample_rate * 0.06 * max(len(text.strip()), 1)),
            int(self.sample_rate * 0.12),
        )
        chunk_samples = int(self.sample_rate * self._CHUNK_MS / 1000)
        t0 = 0
        while t0 < total_samples:
            n = min(chunk_samples, total_samples - t0)
            t = (np.arange(t0, t0 + n) / self.sample_rate).astype(np.float32)
            # Gentle fade so concatenated chunks don't click.
            wave = 0.25 * np.sin(2 * np.pi * 220.0 * t)
            yield float_to_pcm16(wave)
            t0 += n
            await asyncio.sleep(self._CHUNK_MS / 1000)


# --------------------------------------------------------------------------- #
# System engine (no GPU) — REAL, intelligible speech for cross-platform local
# testing. macOS uses the built-in `say`; Windows/Linux use pyttsx3 (SAPI5 /
# espeak). It is the OS voice, NOT a clone — the speaker reference is ignored.
# For the real cloned voice, deploy XTTS to a GPU.
# --------------------------------------------------------------------------- #
class SystemTTSEngine(TTSEngine):
    """Cross-platform local speech without a GPU or model download. Pick a voice
    with ``SYSTEM_VOICE`` (macOS: a `say -v ?` name; pyttsx3: a substring of a
    voice name/id). Output is normalized to 24 kHz mono s16le."""

    _CHUNK_MS = 40

    def __init__(self, voice: Optional[str] = None) -> None:
        self._voice = voice or os.getenv("SYSTEM_VOICE") or os.getenv("SAY_VOICE")
        self._use_say = bool(shutil.which("say"))  # macOS built-in
        if not self._use_say:
            import importlib.util

            if importlib.util.find_spec("pyttsx3") is None:
                raise RuntimeError(
                    "No system TTS available. macOS uses `say`; on Windows/Linux "
                    "install the local extra: `pip install pyttsx3` "
                    "(Linux also needs espeak-ng). Or use the mock engine."
                )

    def _render_say(self, text: str) -> bytes:
        """macOS `say` -> WAV already at 24 kHz mono s16le."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        try:
            cmd = ["say", "-o", path, "--file-format=WAVE", "--data-format=LEI16@24000"]
            if self._voice:
                cmd += ["-v", self._voice]
            cmd.append(text)
            subprocess.run(cmd, check=True, capture_output=True)
            with wave.open(path, "rb") as w:
                return w.readframes(w.getnframes())
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)

    def _render_pyttsx3(self, text: str) -> bytes:
        """pyttsx3 (Windows SAPI5 / Linux espeak) -> WAV at the driver's native
        rate; downmix + resample to 24 kHz mono s16le."""
        import pyttsx3

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        try:
            engine = pyttsx3.init()
            if self._voice:
                needle = self._voice.lower()
                for v in engine.getProperty("voices"):
                    if needle in f"{v.id} {getattr(v, 'name', '')}".lower():
                        engine.setProperty("voice", v.id)
                        break
            engine.save_to_file(text, path)
            engine.runAndWait()
            with contextlib.suppress(Exception):
                engine.stop()
            with wave.open(path, "rb") as w:
                rate, nch = w.getframerate(), w.getnchannels()
                pcm = w.readframes(w.getnframes())
            if nch == 2:
                pcm = _stereo_to_mono(pcm)
            return _resample_pcm16(pcm, rate, self.sample_rate)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)

    async def synthesize(
        self, text: str, speaker_reference_url: Optional[str]
    ) -> AsyncIterator[bytes]:
        text = text.strip()
        if not text:
            return
        render = self._render_say if self._use_say else self._render_pyttsx3
        pcm = await asyncio.to_thread(render, text)
        # Slice into ~40 ms frames so it streams like a real engine, not one blob.
        step = int(self.sample_rate * self._CHUNK_MS / 1000) * 2  # *2 = s16 bytes
        for i in range(0, len(pcm), step):
            yield pcm[i : i + step]


# --------------------------------------------------------------------------- #
# Real engine — XTTS-v2 zero-shot cloning + streaming inference.
# --------------------------------------------------------------------------- #
class XTTSEngine(TTSEngine):
    """XTTS-v2 (Coqui). Loads once onto the GPU and stays warm. Conditioning
    latents for a given reference clip are computed once and cached, so only the
    first request for a new voice pays the (~few hundred ms) cloning cost."""

    def __init__(self, language: str = "en") -> None:
        self._language = language
        self._model = None
        self._device = "cpu"
        self._cond_cache: dict[str, tuple] = {}
        self._cond_locks: dict[str, asyncio.Lock] = {}

    def load(self) -> None:
        """Heavy, synchronous model load. Call once at process startup."""
        # XTTS-v2 is under Coqui's CPML license and prompts an interactive
        # "do you agree? (y/n)" on first download — which would hang forever in a
        # headless container. Pre-agree so the download is non-interactive.
        os.environ.setdefault("COQUI_TOS_AGREED", "1")
        # Fixed cache dir (coqui-tts honours TTS_HOME). The Cerebrium build bakes
        # the weights here, so runtime finds them on disk and skips the slow
        # ~2 GB download — fast cold starts even with scale-to-zero.
        os.environ.setdefault("TTS_HOME", "/opt/tts")
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        from TTS.utils.manage import ModelManager

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = "tts_models/multilingual/multi-dataset/xtts_v2"
        logger.info("xtts.loading device=%s", self._device)

        # Download (cached on disk) + locate the checkpoint dir.
        ModelManager().download_model(model_name)
        model_dir = os.path.join(
            ModelManager().output_prefix, model_name.replace("/", "--")
        )
        config = XttsConfig()
        config.load_json(os.path.join(model_dir, "config.json"))
        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=model_dir, eval=True)
        if self._device == "cuda":
            model.cuda()
        self._model = model
        logger.info("xtts.loaded")

    async def _conditioning(self, speaker_reference_url: Optional[str]):
        """Resolve (and cache) XTTS conditioning latents for a reference voice.
        Falls back to the model's built-in default speaker if none is given."""
        if not speaker_reference_url:
            key = "__default__"
        else:
            key = hashlib.sha256(speaker_reference_url.encode()).hexdigest()

        if key in self._cond_cache:
            return self._cond_cache[key]

        lock = self._cond_locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key in self._cond_cache:  # another task computed it while we waited
                return self._cond_cache[key]

            if not speaker_reference_url:
                # XTTS ships built-in studio speakers; use one as a sane default.
                speaker = self._model.speaker_manager.speakers["Claribel Dervla"]
                cond = (speaker["gpt_cond_latent"], speaker["speaker_embedding"])
            else:
                audio = await download_reference(speaker_reference_url)
                suffix = ".mp3" if speaker_reference_url.lower().endswith(".mp3") else ".wav"
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                    f.write(audio)
                    ref_path = f.name
                try:
                    cond = await asyncio.to_thread(
                        self._model.get_conditioning_latents, audio_path=[ref_path]
                    )
                finally:
                    os.unlink(ref_path)

            self._cond_cache[key] = cond
            return cond

    async def synthesize(
        self, text: str, speaker_reference_url: Optional[str]
    ) -> AsyncIterator[bytes]:
        if self._model is None:
            raise RuntimeError("XTTSEngine.load() was not called")

        gpt_cond_latent, speaker_embedding = await self._conditioning(
            speaker_reference_url
        )

        # XTTS `inference_stream` is a blocking generator on the GPU. Run it in a
        # worker thread and hand each chunk to the event loop the instant it's
        # ready, so the WebSocket flushes audio without blocking the loop.
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        _DONE = object()

        def _produce() -> None:
            try:
                stream = self._model.inference_stream(
                    text,
                    self._language,
                    gpt_cond_latent,
                    speaker_embedding,
                    stream_chunk_size=20,
                    enable_text_splitting=True,
                )
                for chunk in stream:
                    pcm = float_to_pcm16(chunk.detach().cpu().numpy())
                    loop.call_soon_threadsafe(queue.put_nowait, pcm)
            except Exception as exc:  # surface to the consumer
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _DONE)

        producer = asyncio.create_task(asyncio.to_thread(_produce))
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            await producer


def load_engine() -> TTSEngine:
    """Pick the engine via ``TTS_ENGINE``:
      ``mock``   -> tone, no deps, any OS (verify the streaming pipeline / CI).
      ``system`` -> real OS voice, no GPU (macOS `say`, Windows/Linux pyttsx3).
      ``xtts``   -> XTTS-v2 zero-shot voice cloning on a GPU (the real engine).
    Defaults to ``xtts``. Back-compat: ``TTS_MOCK=1`` -> mock, ``TTS_MOCK=say``
    -> system."""
    engine = (os.getenv("TTS_ENGINE") or "").lower()
    if not engine:
        legacy = os.getenv("TTS_MOCK", "0").lower()
        engine = {"1": "mock", "say": "system"}.get(legacy, "xtts")

    if engine == "mock":
        logger.info("engine=mock")
        return MockTTSEngine()
    if engine in ("system", "say"):
        logger.info("engine=system")
        return SystemTTSEngine()
    logger.info("engine=xtts")
    xtts = XTTSEngine(language=os.getenv("TTS_LANGUAGE", "en"))
    xtts.load()
    return xtts
