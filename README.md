# AI-Voice — local voice & text Q&A over your own documents

A fully **local, private** assistant that answers questions about your own
documents — by voice or by text. Drop in PDFs, notes, or reports, then ask
questions out loud or in a chat box; answers are grounded in what you've
indexed, with citations, and read back to you in a natural neural voice.

Everything runs on your machine: the language model (via [Ollama](https://ollama.com)),
the embeddings, the vector store, speech-to-text, and text-to-speech. No data
leaves your computer and there are no API keys.

The web UI is branded **Marginalia**.

---

## Highlights

- **Three front-ends, one brain** — a text REPL, a local-mic voice pipeline,
  and a FastAPI web app all share the same LangGraph agent and RAG stack, so
  behaviour is identical everywhere.
- **Advanced RAG** — hybrid dense (vector) + sparse (BM25) retrieval, MMR
  diversification, and LLM-based multi-query expansion for short, noisy voice
  queries. Answers are grounded in your documents and cite their sources.
- **Natural voice** — neural TTS via [Piper](https://github.com/OHF-Voice/piper1-gpl),
  with prosody tuned to sound less robotic. Falls back to the browser's built-in
  speech engine when Piper isn't installed.
- **Real-time voice with barge-in** — Silero VAD detects when you start
  speaking and interrupts the assistant mid-sentence, like a real conversation.
- **RAG-first grounding** — instead of hoping a small local model decides to
  call a search tool, the agent retrieves relevant passages on *every* turn and
  injects them into context. Reliable document Q&A without tool misfires.
- **Drop-in document management** — upload, list, and remove documents from the
  web UI; re-ingesting a file overwrites rather than duplicates its chunks.

Supported document types: `.pdf`, `.docx`, `.txt`, `.md` / `.markdown`,
`.html` / `.htm`, `.log`.

---

## Architecture

```mermaid
flowchart LR
    subgraph FE["Front-ends"]
        T["main_text.py<br/>(text REPL)"]
        V["main_voice.py<br/>(Pipecat mic)<br/>Whisper · Piper · Silero VAD"]
        W["server.py<br/>(FastAPI web — Marginalia)<br/>browser + server Piper TTS"]
    end

    subgraph CORE["Shared core"]
        R["AgentRunner"]
        subgraph G["LangGraph agent"]
            direction LR
            S((START)) --> RET[retrieve] --> AG[agent]
            AG -->|tool_calls| TL[tools] --> AG
            AG -->|empty reply| RT[retry] --> E((END))
            AG --> E
        end
        RAG["Advanced RAG<br/>hybrid dense + BM25 · MMR<br/>+ query expansion"]
        LLM["Ollama LLM<br/>(chat + embeddings)"]
        DB[("Chroma vector store<br/>data/chroma_db")]
    end

    T --> R
    V --> R
    W --> R
    R --> G
    RET --> RAG
    RAG --> DB
    AG --> LLM
    RAG --> LLM
```

The LangGraph agent runs `START → retrieve → agent → (tools | retry) → END`.
The `retrieve` node performs advanced RAG every turn and stashes the passages in
state; the `agent` node answers from them. An empty-response guard retries with
an explicit nudge so the voice layer never gets silence.

---

## Tech stack

| Layer            | Technology                                                            |
|------------------|-----------------------------------------------------------------------|
| LLM              | Ollama (`qwen-128k:latest` by default) via `langchain-ollama`         |
| Agent runtime    | LangGraph (stateful graph + `MemorySaver` per-thread history)         |
| Embeddings       | Ollama `nomic-embed-text`                                              |
| Vector store     | Chroma (persisted to `data/chroma_db/`)                               |
| Retrieval        | Dense (MMR) + BM25 `EnsembleRetriever` + multi-query expansion         |
| Speech-to-text   | faster-whisper (voice pipeline) / browser Web Speech API (web UI)     |
| Text-to-speech   | Piper neural TTS, browser `speechSynthesis` fallback                   |
| Voice pipeline   | Pipecat + Silero VAD (with barge-in / interruptions)                  |
| Web backend      | FastAPI + Uvicorn, Server-Sent Events for streaming                   |

---

## Prerequisites

1. **Python 3.10+**
2. **[Ollama](https://ollama.com)** installed and running, with the chat and
   embedding models pulled:
   ```bash
   ollama serve                       # in its own terminal
   ollama pull nomic-embed-text       # embeddings for RAG

   # The default chat model is "qwen-128k:latest". Pull a Qwen model and tag it,
   # or point config.py / OLLAMA_MODEL at any model you already have, e.g.:
   ollama pull qwen2.5:7b
   ```
   > The repo defaults to a model named `qwen-128k:latest` (a long-context Qwen
   > variant). Use whatever model you have — just set `ollama_model` in
   > `config.py` or the environment to match. The LLM is run with reasoning/
   > thinking **disabled** to keep latency low and avoid `<think>` blocks leaking
   > into speech.

---

## Installation

```bash
git clone https://github.com/Artechie0806/AI-Voice.git
cd AI-Voice

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The `requirements.txt` is layered — the agent, RAG, web, and Piper TTS
dependencies are all you need for the web UI and text REPL. The heavier
local-mic voice stack (`pipecat-ai`, `sounddevice`, Whisper) is only required
for `main_voice.py`.

---

## Quick start

### 1. Index some documents

Put files in the `docs/` folder (a `sample_handbook.md` is included), then:

```bash
python ingest.py                 # ingest everything under ./docs
python ingest.py report.pdf      # or a single file
python ingest.py docs/ refs/     # or multiple paths
```

Re-running is safe — chunk IDs are content-stable, so existing chunks are
overwritten instead of duplicated. (You can also upload documents straight from
the web UI, which ingests them automatically.)

### 2. Run a front-end

**Web app (recommended)** — chat + voice "Conversation" tab, drag-and-drop
upload, document management, sources panel:

```bash
python server.py
# open http://localhost:8000
```

**Text REPL** — fastest way to validate the agent works:

```bash
python main_text.py
```

**Local-mic voice pipeline** — talk to it, it talks back, barge-in supported:

```bash
pip install "pipecat-ai[silero,whisper,local]" sounddevice
python main_voice.py
```

> The web UI uses your **browser's** speech recognition (Chrome/Edge) for the
> Conversation tab and serves neural audio from the server's Piper voice. The
> `main_voice.py` pipeline uses **local** Whisper + Piper end-to-end and needs
> no browser.

### Optional: download a Piper voice

For the most natural web-UI voice, download a Piper model once (otherwise the
UI falls back to the browser's speech engine):

```bash
python -m piper.download_voices en_US-ryan-high
```

Models are looked up under `models/piper/` (configurable). A bundled
`en_US-lessac-medium` voice is included to get you started.

---

## Configuration

All knobs live in [`config.py`](config.py) and can be overridden with
environment variables. The most useful ones:

| Setting (env var)              | Default                  | What it does                                              |
|--------------------------------|--------------------------|----------------------------------------------------------|
| `OLLAMA_HOST`                  | `http://localhost:11434` | Ollama server URL                                        |
| `ollama_model` (`config.py`)   | `qwen-128k:latest`       | Chat model                                               |
| `RAG_ENABLED`                  | `true`                   | Toggle document grounding                                |
| `RAG_EMBED_MODEL`              | `nomic-embed-text`       | Ollama embedding model                                   |
| `RAG_DOCS_DIR`                 | `docs`                   | Where uploaded/ingested files are stored                 |
| `RAG_PERSIST_DIR`              | `data/chroma_db`         | Chroma vector-store location                             |
| `RAG_TOP_K`                    | `4`                      | Passages injected per turn                               |
| `RAG_QUERY_EXPANSION`          | `true`                   | LLM paraphrases the query for better recall              |
| `RAG_DENSE_WEIGHT` / `_BM25_`  | `0.6` / `0.4`            | Hybrid retrieval blend                                   |
| `WHISPER_MODEL`                | `small.en`               | STT model for the voice pipeline                         |
| `WHISPER_DEVICE`               | `cpu`                    | `cpu` or `cuda`                                          |
| `PIPER_VOICE`                  | `en_US-ryan-high`        | Neural TTS voice                                         |
| `PIPER_TTS_ENABLED`            | `true`                   | Serve Piper audio to the web UI (`/api/tts`)             |
| `PIPER_USE_CUDA`               | `false`                  | Run Piper on GPU                                          |

`num_ctx` (context window) and `num_predict` (max reply length) are also in
`config.py` — lower `num_ctx` (e.g. `4096`) if generation feels heavy on a
low-end machine.

---

## How RAG-first grounding works

Small local models call tools unreliably — they'll answer "how are you" with the
time, or a document question with hallucinated weather. So instead of binding
document search as a tool the model has to *choose* to use, the graph:

1. **Retrieves on every turn.** The `retrieve` node searches your indexed
   documents for the latest question and injects the top passages directly into
   the prompt as the model's "source of truth."
2. **Stacks three advanced-RAG techniques** in `agent/rag/retriever.py`:
   - **Hybrid dense + sparse** — vector similarity (meaning) fused with BM25
     (exact keywords / acronyms / proper nouns) via an `EnsembleRetriever`.
   - **MMR diversification** — avoids returning four near-duplicate chunks.
   - **Multi-query expansion** — the LLM rewrites a terse spoken query into a
     few paraphrases and searches them all, markedly improving recall.
3. **Stays honest** — if the passages don't contain the answer, the assistant
   says so rather than guessing. General chit-chat, definitions, and creative
   requests are answered normally from the model's own knowledge.

By default **no utility tools are bound** to the model — the example
time/weather/reminder tools in `agent/tools.py` are stubs kept for reference.
Add real tools to the `TOOLS` list once they're implemented.

---

## Project structure

```
AI-Voice/
├── main_text.py          # Phase 1: text REPL
├── main_voice.py         # Phase 2: local-mic voice pipeline (Pipecat)
├── server.py             # FastAPI web backend (serves the "Marginalia" UI)
├── ingest.py             # CLI to index documents into Chroma
├── config.py             # Central config / latency & RAG knobs
├── requirements.txt
├── agent/
│   ├── graph.py          # LangGraph agent (retrieve → agent → tools/retry)
│   ├── llm.py            # ChatOllama wrapper (+ prewarm, thinking disabled)
│   ├── runner.py        # Token streaming, sentence chunking, interrupt handling
│   ├── tools.py         # Tool definitions + passage formatting
│   └── rag/
│       ├── store.py     # Chroma store, embeddings, ingestion, source mgmt
│       └── retriever.py # Hybrid retrieval + query expansion
├── web/
│   └── index.html       # Single-page UI (Chat + Conversation tabs)
├── docs/                 # Your source documents (sample_handbook.md included)
├── models/piper/         # Piper TTS voice models
└── data/chroma_db/       # Persisted vector store (regenerate with ingest.py)
```

---

## Web API

The FastAPI backend exposes:

| Method & path     | Purpose                                                          |
|-------------------|------------------------------------------------------------------|
| `GET  /`          | The single-page web app                                          |
| `GET  /api/status`| Models, Ollama reachability, chunk count, TTS readiness          |
| `GET  /api/documents` | Indexed source files (+ chunk counts)                       |
| `POST /api/upload`| Upload files and ingest them into the vector store              |
| `POST /api/delete`| Remove a document and its chunks                                |
| `POST /api/tts`   | Synthesize one chunk of text with Piper, returns WAV            |
| `POST /api/chat`  | Stream a grounded answer via Server-Sent Events                 |

The chat stream emits `delta` (answer text), `status` (e.g. "Searching your
documents…"), `sources` (citations), `done`, and `error` events.

---

## Troubleshooting

- **"Ollama: unreachable" in the UI** — start `ollama serve` and confirm the
  model in `config.py` is pulled (`ollama list`).
- **No answers / "no documents indexed"** — run `python ingest.py` (and pull
  `nomic-embed-text` for embeddings).
- **Robotic / browser voice instead of neural** — download a Piper voice
  (`python -m piper.download_voices en_US-ryan-high`) and restart the server.
- **Conversation tab does nothing** — browser speech recognition needs
  Chrome or Edge on `localhost`, and microphone permission must be granted.
- **Generation feels slow** — lower `num_ctx` in `config.py`, use a smaller
  model, or set `WHISPER_DEVICE=cuda` / `PIPER_USE_CUDA=true` if you have a GPU.

---

## Privacy

Everything runs locally — the LLM, embeddings, vector store, STT, and TTS. Your
documents and conversations never leave your machine, and no API keys are
required.
