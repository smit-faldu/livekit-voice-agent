# Local Voice Assistant

A voice assistant you talk to in the browser, built on **LiveKit Agents** and running on your own machine:

| Part | What it uses | Where it runs |
|---|---|---|
| Media transport (WebRTC) | self-hosted `livekit-server` | local |
| Voice activity detection | Silero VAD | local (CPU) |
| Turn detection | LiveKit turn detector `v1-mini` | local (CPU) |
| Speech-to-text | faster-whisper `base.en` with live interim transcripts (VAD-driven) | local (CPU) |
| Brain | LangGraph + LangChain → **Gemini** (with tools) | Google API, **text only** |
| Text-to-speech | Piper `en_US-lessac-low` | local (CPU) |
| Web app + token API | React (Vite) + FastAPI | local |

Your audio never leaves your machine. The only outside connection is Gemini, which receives the transcribed text.

```
Browser (React, livekit-client)
  │ 1. POST /api/token (Bearer APP_ACCESS_KEY) ──> server.py :3000  (FastAPI + frontend + agent worker)
  │ 2. WebSocket + WebRTC audio ────────────────> livekit-server :7880
                                                      │ dispatches the job to the agent
                                                      ▼
                       agent: Silero VAD → turn detector → Whisper STT (interim + final) → LangGraph/Gemini → Piper
```

---

## 1. Prerequisites

Tested on Windows 11 (CPU only, 8 GB RAM). macOS and Linux work with the equivalent commands.

| Tool | Version tested | Install |
|---|---|---|
| **uv** (Python manager) | 0.11 | `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` ([docs](https://docs.astral.sh/uv/)) |
| **Python** | 3.14 | installed by uv automatically (`.python-version`) |
| **Node.js** | 24 | https://nodejs.org (needed to build the frontend) |
| **LiveKit server** | 1.13.7 | see step 2 |
| **LiveKit CLI** `lk` (optional) | 2.18 | `winget install LiveKit.LiveKitCLI` |
| **Gemini API key** | – | https://aistudio.google.com/apikey |

Plan for about 2 GB of disk (models plus dependencies) and about 0.7 GB of free RAM while the app runs.

---

## 2. Install the LiveKit server (self-hosted, no LiveKit Cloud)

**Windows:** download the latest `livekit_<version>_windows_amd64.zip` from
https://github.com/livekit/livekit/releases/latest and put `livekit-server.exe` in the project root (it's gitignored) or anywhere on your `PATH`.

**macOS:** `brew install livekit`  **Linux:** `curl -sSL https://get.livekit.io | bash`

Check it: `livekit-server --version`

---

## 3. Get the project and install dependencies

```
git clone <this repo> "livekit voice agent"
cd "livekit voice agent"

uv sync                          # Python deps into .venv
cd frontend && npm install && cd ..   # frontend deps
```

---

## 4. Create `.env.local`

Create `.env.local` in the project root. It's gitignored, so never commit it.

```
# LiveKit server connection. Pick your own key and secret (the secret should be long and random);
# the server is started with the same pair in step 6.
LIVEKIT_URL=ws://127.0.0.1:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=replace-with-a-long-random-secret

# Gemini (the only external service)
GOOGLE_API_KEY=your-gemini-api-key

# Password the browser must send to get a room token
APP_ACCESS_KEY=replace-with-a-random-key
```

Generate random values with:
```
uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
```

---

## 5. Download the local models (once)

`server.py` runs with Hugging Face **offline** (`HF_HUB_OFFLINE=1`) for privacy, so download the models once before the first start:

```
# Speech-to-text: faster-whisper base.en (~145 MB) → models/whisper
# (other sizes: tiny.en faster, small.en more accurate; select with env STT_MODEL)
uv run python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', download_root='models/whisper')"

# Text-to-speech: Piper voice (~60 MB) → models/piper
uv run python -m piper.download_voices --download-dir models/piper en_US-lessac-low
```

Silero VAD and the turn detector come bundled with the Python packages, so they need no download.

Optional check that both work:
```
uv run agent/stt_streaming.py some_speech.wav      # streaming Whisper: interim + final transcripts with timing
uv run agent/stt_local.py some_speech.wav   # Whisper: transcript + speed
uv run agent/tts_local.py "Hello there"      # writes models/tts_test.wav
```

---

## 6. Run (2 terminals)

**Terminal 1: LiveKit server**, using the key and secret from `.env.local`:
```
livekit-server --dev --keys "devkey: replace-with-a-long-random-secret"
```
(On Windows with the exe in the project root: `.\livekit-server.exe --dev --keys "..."`)

**Terminal 2: the app** (web page + token API + agent, in one process):
```
uv run server.py
```

Open **http://localhost:3000**, enter your `APP_ACCESS_KEY`, click **Start conversation**, and allow microphone access. Talk, or type in the chat box.

- The first run builds the React app (`frontend/dist`). It rebuilds automatically when `frontend/src` changes.
- The first conversation takes a few seconds longer while the models load into RAM.

Things to try: "What time is it?", "What is 17.5 percent of 2480?", then follow-up questions (it remembers the conversation).

---

## Run on Google Colab (one command)

Colab accepts no incoming connections, so `colab_run.py` sets everything up and exposes it through **Cloudflare quick tunnels**: one for the web app, one for LiveKit signaling. The tunnels carry only HTTP/WebSocket. The WebRTC **audio** goes through a **TURN relay**, which both your browser and Colab reach outbound. The audio stays end-to-end encrypted between browser and LiveKit; the relay can't decrypt it.

1. In Colab, open **Secrets** (key icon), enable notebook access, and add:
   - `GOOGLE_API_KEY`
   - TURN relay, either
     - `CF_TURN_KEY_ID` + `CF_TURN_API_TOKEN`: Cloudflare dashboard → Realtime → TURN Server → create a key (free tier), or
     - `TURN_HOST` + `TURN_USERNAME` + `TURN_CREDENTIAL`: any TURN provider (for example the metered.ca free tier; use its host such as `global.relay.metered.ca`).
   - optional `APP_ACCESS_KEY` (otherwise a random one is printed)
2. Run one cell:
   ```
   !git clone https://github.com/smit-faldu/livekit-voice-agent.git
   %cd livekit-voice-agent
   %run colab_run.py
   ```
   Use `%run`, not `!python`: only `%run` can read Colab secrets.
3. Open the printed `https://….trycloudflare.com` link and enter the printed access key.

The script installs uv, Node 22, livekit-server and cloudflared, downloads the models, and generates fresh LiveKit keys plus `livekit.yaml`. It then starts livekit-server, `server.py` and both tunnels. Logs go to `debug/colab-logs/`. Stop by interrupting the cell. The tunnel URLs change on every run.

## Test STT accuracy on your own voice

Speech models differ most on *your* accent and mic, so measure on your voice:
```
$env:SAVE_UTTERANCES="debug/utterances"; uv run server.py   # talk in the browser; each sentence is saved as .wav + .txt
uv run agent/compare_stt.py debug/utterances tiny.en base.en small.en   # Whisper sizes on the same recordings
```
For a word error rate, add `<name>.ref.txt` with what you really said next to a `.wav`. Then pick the winner with `$env:STT_MODEL="..."`.

## Other ways to run

| Goal | Command |
|---|---|
| Talk in the terminal (no browser, no LiveKit server) | `uv run agent/main.py console` |
| Text chat with the brain only (LangGraph + Gemini) | `uv run agent/graph.py` |
| Frontend hot reload while editing UI | `uv run server.py` + `cd frontend && npm run dev` → http://localhost:5173 |
| Learning scripts, one per phase | `uv run steps/0N_*.py dev` (see `path.md`) |

---

## Configuration

| What | Where | Default |
|---|---|---|
| Whisper size | env `STT_MODEL` = `tiny.en` / `base.en` / `small.en` (download first) | `base.en` |
| Interim transcript rate | `agent/stt_streaming.py` → `INTERIM_EVERY` | 1.0 s of speech |
| Piper voice ([voice list](https://huggingface.co/rhasspy/piper-voices)) | `agent/main.py` → `PiperTTS(voice=...)` | `en_US-lessac-low` |
| Gemini model and system prompt | `agent/graph.py` → `MODEL`, `SYSTEM_PROMPT` | `gemini-3.5-flash-lite` |
| Tools | `agent/graph.py` → `TOOLS` | date/time, calculator |
| Turn timing | `agent/main.py` → `endpointing`, VAD `min_silence_duration` | 0.3–2.5 s, 0.3 s |
| Preemptive generation (start Gemini before turn is confirmed) | `agent/main.py` → `preemptive_generation` | on |
| CPU threads per model | `WhisperSTT(cpu_threads=)`, `PiperTTS(threads=)` | 4, 2 |
| Debug logs (turn-detector predictions etc.) | PowerShell: `$env:AGENT_LOG_LEVEL="DEBUG"; uv run server.py` | INFO |
| Port | `server.py` → `PORT` | 3000 |

To switch Whisper model or Piper voice, download the new model first (step 5), because the server runs offline.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `port 3000 is already in use` | An old server is still running. Stop it (Task Manager → `python.exe`) and start again. |
| Status "pre-connect-buffering" → "failed" | No agent is running. Start the app with `uv run server.py`, **not** `uvicorn backend.api:app` (that old command serves only the page and tokens, with no agent). |
| Agent never joins / status "failed" | Is `livekit-server` running, and does `--keys` match `.env.local`? Is more than one agent worker running? |
| `401` / "Wrong access key" | The browser key must equal `APP_ACCESS_KEY` in `.env.local`. |
| Mic button crossed out | Allow microphone access for `localhost:3000` in the browser. |
| Start does nothing | Click again or reload the page (a prefetched token can be stale after a server restart). |
| Words wrong / names misheard | Record and compare models (section above); try `STT_MODEL=small.en`. |
| Slow replies | Plug in the laptop charger (the CPU is throttled on battery), close heavy apps, try `tiny.en`. The per-turn latency is printed in the server log. |
| `LocalEntryNotFoundError` / model not found | Run the downloads in step 5. |
| Gemini `503 Service Unavailable` | Google is overloaded; the client retries automatically. |

---

## Project layout

```
server.py          single entry point: FastAPI + built frontend + agent worker (one process)
agent/
  main.py          AgentSession: VAD, turn detector, STT, LLM, TTS, latency logs
  graph.py         LangGraph brain: Gemini + tools (spoken text via get_stream_writer)
  stt_streaming.py Whisper + VAD as a streaming LiveKit STT (interim + final transcripts, used)
  compare_stt.py   compare Whisper sizes on recorded utterances (accuracy + speed)
  stt_local.py     faster-whisper as a batch LiveKit STT plugin (wrapped by stt_streaming.py)
  tts_local.py     Piper as a LiveKit TTS plugin
backend/api.py     /api/token (auth, 10-min tokens, agent dispatch), serves frontend/dist
frontend/          React + Vite app (livekit-client, @livekit/components-react)
steps/             learning scripts for phases 1–5
models/            downloaded weights (gitignored)
path.md            learning journal: every phase explained
CLAUDE.md          project rules for Claude Code
```
