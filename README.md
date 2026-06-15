<div align="center">

# 🎙️ voice-clone-tts

### Streaming, zero-shot voice cloning over WebSockets.

Self-host an **open-weight cloning TTS** on a GPU, stream it into a **LiveKit**
voice agent with low time-to-first-byte, and develop **locally on any OS**, no GPU required.

<br/>

[![License: MIT](https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LiveKit](https://img.shields.io/badge/LiveKit-00B8D9?style=for-the-badge&logo=livekit&logoColor=white)](https://livekit.io/)
[![Cerebrium](https://img.shields.io/badge/Cerebrium-6D28D9?style=for-the-badge)](https://www.cerebrium.ai/)
[![XTTS--v2](https://img.shields.io/badge/XTTS--v2-Coqui-FF7A00?style=for-the-badge)](https://github.com/coqui-ai/TTS)

[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-6366F1.svg?style=flat-square)](#-contributing)
[![Stars](https://img.shields.io/github/stars/Neeraj-2311/voice-clone-tts?style=flat-square&color=6366F1)](https://github.com/Neeraj-2311/voice-clone-tts/stargazers)
[![Runs on macOS · Windows · Linux](https://img.shields.io/badge/runs%20on-macOS%20·%20Windows%20·%20Linux-555?style=flat-square)](#-platform-support)

**[Quickstart](#-quickstart)** &nbsp;·&nbsp; **[Engines](#-engines)** &nbsp;·&nbsp; **[Deploy](#%EF%B8%8F-deploy-to-cerebrium)** &nbsp;·&nbsp; **[LiveKit](#-use-it-in-your-livekit-agent)**

</div>

<br/>

```
   speaker_reference_url  (a public ~10s clip of the voice to clone)
                │
                ▼
  LiveKit Agent  ──text chunks──▶  ┌─────────────────────────────┐ ──PCM (24 kHz)──▶  LiveKit Agent
  (STT ▸ LLM)      /v1/tts/stream  │   voice-clone-tts            │   streamed as it       (plays it)
                                   │   FastAPI + XTTS-v2 on a     │   is generated
                ◀──audio chunks──  │   warm GPU (Cerebrium)       │
                                   └─────────────────────────────┘
   Develop locally with no GPU:  mock (tone)  ·  system voice (say / pyttsx3)
```

<br/>

> [!IMPORTANT]
> **The default voice model is non-commercial.** This repo implements cloning with
> **XTTS-v2 (Coqui)**, released under the **Coqui Public Model License (CPML),
> non-commercial use only**. The service code here is MIT, but the XTTS weights are
> **not** licensed for commercial use. For a commercial/production deployment, swap
> in a permissively-licensed engine (e.g. **Chatterbox**, MIT) via the `TTSEngine`
> interface. See [Model & license](#-model--license).

<br/>

## ✨ Highlights

- 🌊 **Streaming, not request/response.** A FastAPI WebSocket accepts text and yields raw PCM audio chunks the instant they're produced, low TTFB for real-time voice.
- 🧬 **Zero-shot cloning on the fly.** Pass a `speaker_reference_url` (a public ~10s wav/mp3); the engine conditions on that voice and caches the latents per voice.
- 🔥 **Warm model.** Weights load once at startup and stay resident in GPU memory; on Cerebrium they're baked into the image so cold starts skip the download.
- 🧩 **Swappable engines.** One `TTS_ENGINE` env var switches between a mock, an OS voice, and real XTTS, no code changes.
- 💻 **Cross-platform local dev.** Runs on macOS, Windows, and Linux with no GPU for development.
- 🤖 **LiveKit-ready.** Ships a drop-in `CerebriumTTS` plugin.

<br/>

## 🧩 Engines

Pick one with the `TTS_ENGINE` environment variable. Every engine emits identical
output: raw **PCM s16le, mono, 24 kHz**.

| `TTS_ENGINE` | Engine | Needs | Use it for |
|---|---|---|---|
| `mock` | tone generator | nothing | verifying the WebSocket pipeline / CI, any OS |
| `system` | OS voice (`say` / `pyttsx3`) | `pyttsx3` on Windows/Linux | hearing real words locally without a GPU |
| `xtts` *(default)* | XTTS-v2 (Coqui) | GPU + `torch` / `coqui-tts` | the real, cloned voice (deployed) |

<br/>

## 💻 Platform support

| | macOS | Windows | Linux |
|---|:---:|:---:|:---:|
| Deploy to Cerebrium (XTTS on GPU) | ✅ | ✅ | ✅ |
| Local **mock** (tone, pipeline test) | ✅ | ✅ | ✅ |
| Local **system** voice (real words, no GPU) | ✅ `say` | ✅ `pyttsx3` | ✅ `pyttsx3` ¹ |
| Local **XTTS** (real cloning) | ⚠️ CPU, very slow | ✅ NVIDIA GPU | ✅ NVIDIA GPU |

¹ Linux also needs `espeak-ng` (`sudo apt-get install -y espeak-ng`). The GPU
lives in the cloud, so **deployment works from any OS** regardless of local hardware.

<br/>

## 🔌 WebSocket protocol

`ws[s]://<host>/v1/tts/stream`

```jsonc
// client -> server (one or more text frames)
{ "text_chunk": "Hey, great to meet you.", "speaker_reference_url": "https://.../voice.wav" }
{ "eos": true }                     // end of stream (or {"flush": true} between utterances)

// server -> client
<binary>                            // raw PCM s16le, mono, 24 kHz, streamed
{ "type": "flushed" }               // after each utterance is fully synthesized
{ "type": "done" }                  // after eos; the server then closes cleanly (code 1000)
{ "type": "error", "message": "…" } // on failure
```

<br/>

## 🚀 Quickstart

> Uses [`uv`](https://github.com/astral-sh/uv) (fast, cross-platform). Plain
> `pip` / `venv` works too, see the collapsible blocks.

### 1. Pipeline test, mock engine (any OS, no GPU)

Verifies the full streaming path without CUDA or a model download.

```bash
uv venv -p 3.11
uv pip install fastapi "uvicorn[standard]" websockets httpx numpy

TTS_ENGINE=mock uv run python main.py     # terminal 1, serves on :8000
uv run python test_client.py              # terminal 2, prints TTFB, writes output_cloned.wav
```

<details><summary>Windows (PowerShell)</summary>

```powershell
uv venv -p 3.11
uv pip install fastapi "uvicorn[standard]" websockets httpx numpy
$env:TTS_ENGINE="mock"; uv run python main.py     # terminal 1
uv run python test_client.py                       # terminal 2
```
</details>

<details><summary>Plain pip / venv (no uv)</summary>

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install fastapi "uvicorn[standard]" websockets httpx numpy
TTS_ENGINE=mock python main.py
python test_client.py
```
</details>

The mock emits a tone, so this confirms the *pipeline* (streaming, framing,
LiveKit integration), not voice quality.

#### Benchmark

```bash
uv run python benchmark.py --concurrency 1
uv run python benchmark.py --concurrency 4        # throughput under load
```

### 2. Hear a real voice locally, system engine (any OS, no GPU)

Real spoken words via the OS voice (not a clone). Perfect for demoing an agent
end to end without a GPU.

```bash
# macOS  : nothing extra, uses the built-in `say`
# Windows: uv pip install pyttsx3            (built-in SAPI5)
# Linux  : uv pip install pyttsx3  &&  sudo apt-get install -y espeak-ng

TTS_ENGINE=system uv run python main.py
uv run python test_client.py
```

Pick a voice with `SYSTEM_VOICE` (macOS: a `say -v ?` name like `Daniel`;
pyttsx3: any substring of an installed voice's name).

### 3. Real XTTS engine (GPU)

The actual cloned voice. Practical only on a machine with an **NVIDIA GPU**
(XTTS on CPU / Apple-MPS is far too slow). In production this runs on Cerebrium.

```bash
uv pip install -r requirements.txt          # torch + coqui-tts (~GBs)
TTS_ENGINE=xtts uv run python main.py
uv run python test_client.py --speaker-url https://example.com/your_10s_voice.wav
```

First call downloads XTTS-v2 (~2 GB) and computes the voice's latents; later
calls reuse the cached latents.

<br/>

## ☁️ Deploy to Cerebrium

```bash
uv pip install cerebrium             # or: uv tool install cerebrium
cerebrium login                      # opens the browser to authenticate
cerebrium deploy                     # builds the image (bakes XTTS weights) and goes live
```

`cerebrium deploy` prints your endpoint base. The WebSocket URL is that base with
`wss://` and the route appended:

```
wss://api.<region>.cerebrium.ai/v4/<project-id>/voice-clone-tts/v1/tts/stream
```

Grab a JWT from the dashboard (Project → API Keys) and smoke-test it live:

```bash
uv run python test_client.py \
  --url  wss://api.<region>.cerebrium.ai/v4/<project-id>/voice-clone-tts/v1/tts/stream \
  --token "$CEREBRIUM_JWT" \
  --speaker-url https://example.com/your_10s_voice.wav
```

Tuning lives in `cerebrium.toml`: GPU type (`compute`), `min_replicas` (set `1`
to avoid cold starts), `max_replicas`, and `deployment_initialization_timeout`.
The XTTS weights are baked into the image at build time, so cold starts load from
disk instead of re-downloading.

<br/>

## 🤖 Use it in your LiveKit Agent

Copy `livekit_plugin.py` into your agent project:

```python
import os
from livekit.agents import AgentSession
from livekit.plugins import deepgram, openai      # your existing STT + LLM
from livekit_plugin import CerebriumTTS

session = AgentSession(
    stt=deepgram.STT(model="nova-3"),
    llm=openai.LLM(model="gpt-4o"),
    tts=CerebriumTTS(
        ws_url="wss://api.<region>.cerebrium.ai/v4/<project-id>/voice-clone-tts/v1/tts/stream",
        token=os.environ["CEREBRIUM_JWT"],
        speaker_reference_url="https://example.com/your_10s_voice.wav",  # the voice to clone
        sample_rate=24000,
    ),
)
```

LiveKit feeds each sentence to `synthesize()`, the plugin streams it over the
WebSocket, and the cloned audio plays back in real time. Point `ws_url` at
`ws://localhost:8000/v1/tts/stream` (no token) to test against a local engine first.

> **Recording a good reference clip:** ~10 to 20 seconds, mono, clean (no music
> or background noise), one speaker, natural delivery. Quality in equals quality
> out, XTTS conditions the whole voice off that single sample.

<br/>

## 📦 Project layout

| File | Purpose |
|---|---|
| `main.py` | FastAPI app: `/health`, `/ready`, and the `/v1/tts/stream` WebSocket |
| `tts_engine.py` | Swappable engines: `MockTTSEngine`, `SystemTTSEngine`, `XTTSEngine` |
| `cerebrium.toml` | Cerebrium deploy config: GPU, replicas, custom ASGI runtime, baked weights |
| `livekit_plugin.py` | The `CerebriumTTS` LiveKit Agents plugin |
| `test_client.py` | Simulates a LiveKit agent; streams tokens, saves `output_cloned.wav` |
| `benchmark.py` | Latency / throughput / concurrency harness |
| `requirements.txt` | Pinned deps (mirror of the `cerebrium.toml` pip block) |

<br/>

## 📝 Model & license

This service implements cloning with **XTTS-v2** (Coqui), the canonical
open-weight model for reference-audio cloning plus chunk streaming, behind a
swappable interface (`tts_engine.py`).

| Part | License | Commercial use |
|---|---|:---:|
| This repo's **service code** | MIT (see [`LICENSE`](LICENSE)) | ✅ allowed |
| Default model **XTTS-v2 (Coqui)** | Coqui Public Model License (CPML) | ❌ **non-commercial only** |

> [!WARNING]
> **The bundled XTTS-v2 weights are licensed for non-commercial use only (CPML).**
> The MIT license covers the code in this repository, not the model. If you run
> this commercially with the XTTS engine, complying with the CPML is your
> responsibility. To go commercial, implement a `TTSEngine` for a
> permissively-licensed model (for example **Chatterbox**, MIT) and return it from
> `load_engine()`, the rest of the service is unchanged.

<br/>

## 🙌 Contributing

Issues and PRs welcome. New `TTSEngine` backends (Chatterbox, Orpheus, Piper,
hosted APIs) are especially nice additions, implement the tiny `TTSEngine`
interface and wire it into `load_engine()`.

<div align="center">
<br/>
Built for real-time voice agents. ⭐ it if it helped.
</div>
