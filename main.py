"""Streaming, voice-cloning TTS service for LiveKit, on Cerebrium (custom runtime).

A single FastAPI app:

  GET  /health              liveness  (200 as soon as the server is up)
  GET  /ready               readiness (200 only once the model is warm on the GPU)
  WS   /v1/tts/stream       the streaming synthesis endpoint

WebSocket protocol
------------------
Client -> server, JSON text frames:
    {"text_chunk": "Hello there.", "speaker_reference_url": "https://.../voice.wav"}
    {"flush": true}                      # optional: end-of-utterance marker

Server -> client:
    <binary>                             # raw PCM s16le, mono, 24 kHz, streamed
    {"type": "flushed"}                  # after each utterance is fully synthesized
    {"type": "error", "message": "..."}  # on failure

The model is loaded ONCE at startup (FastAPI lifespan) and kept warm in GPU
memory, so requests never pay the load cost while the replica is alive.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from tts_engine import TTSEngine, load_engine

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger("tts-service")

# Loaded once, lives in GPU memory for the life of the (warm) container.
_engine: TTSEngine | None = None
_engine_error: str | None = None


async def _load_engine_bg() -> None:
    """Load the (heavy) engine OFF the startup path. The synchronous GPU load
    runs in a worker thread so it neither blocks lifespan startup (the server
    must start answering /health immediately) nor the event loop."""
    global _engine, _engine_error
    try:
        engine = await asyncio.to_thread(load_engine)
        with contextlib.suppress(Exception):
            await engine.warmup()
        _engine = engine
        logger.info("startup: engine ready")
    except Exception as exc:  # surface via /ready instead of crashing the server
        _engine_error = str(exc)
        logger.exception("startup: engine load failed")


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # Kick the load off in the background and return immediately, so uvicorn
    # finishes startup and binds the port. Until the model is warm, /health is
    # 200 (liveness) and /ready is 503 (readiness) — exactly what the Cerebrium
    # probes need to wait correctly instead of hitting a dead socket.
    logger.info("startup: scheduling engine load (server now accepting probes)")
    loader = asyncio.create_task(_load_engine_bg())
    yield
    loader.cancel()
    with contextlib.suppress(Exception):
        await loader
    if _engine is not None:
        await _engine.aclose()


app = FastAPI(title="voice-clone-tts", lifespan=lifespan)


@app.get("/health")
async def health() -> JSONResponse:
    # Liveness: the process is up. Always 200 (don't gate on the model, or
    # Cerebrium would restart us during the cold model load).
    return JSONResponse({"status": "ok"})


@app.get("/ready")
async def ready() -> JSONResponse:
    # Readiness: only take traffic once the model is warm.
    if _engine is not None:
        return JSONResponse({"status": "ready"})
    if _engine_error is not None:
        # Load genuinely failed — report it so the deploy fails fast and loudly
        # instead of silently timing out on a 503 forever.
        return JSONResponse(
            {"status": "error", "message": _engine_error}, status_code=500
        )
    return JSONResponse({"status": "loading"}, status_code=503)


@app.websocket("/v1/tts/stream")
async def tts_stream(ws: WebSocket) -> None:
    await ws.accept()
    if _engine is None:
        await ws.send_json({"type": "error", "message": "engine not ready"})
        await ws.close(code=1013)  # try again later
        return

    try:
        while True:
            raw = await ws.receive_text()
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                await ws.send_json({"type": "error", "message": "invalid json"})
                continue

            # End-of-stream: ack and close the socket cleanly from our side.
            if frame.get("eos"):
                await ws.send_json({"type": "done"})
                break
            # End-of-utterance marker (more text may follow on this connection).
            if frame.get("flush"):
                await ws.send_json({"type": "flushed"})
                continue

            text = (frame.get("text_chunk") or frame.get("text") or "").strip()
            if not text:
                continue
            speaker_url = frame.get("speaker_reference_url") or None

            # Stream PCM straight to the socket as the GPU produces it.
            async for pcm in _engine.synthesize(text, speaker_url):
                await ws.send_bytes(pcm)
            await ws.send_json({"type": "flushed"})

        # Clean WS close (code 1000) so the client's read loop ends gracefully
        # instead of seeing an abrupt TCP drop.
        with contextlib.suppress(Exception):
            await ws.close(code=1000)

    except WebSocketDisconnect:
        logger.info("client disconnected")
    except Exception as exc:  # don't kill the worker on one bad stream
        logger.exception("synthesis error")
        with contextlib.suppress(Exception):
            await ws.send_json({"type": "error", "message": str(exc)})
        with contextlib.suppress(Exception):
            await ws.close(code=1011)


if __name__ == "__main__":
    import os

    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        ws="websockets",
    )
