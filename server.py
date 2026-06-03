"""Web backend for the Voice Document Q&A agent.

A thin FastAPI layer over the existing LangGraph agent + advanced RAG stack.
It serves the single-page frontend and exposes three things the UI needs:

  GET  /                -> the web app (web/index.html)
  GET  /api/status      -> models, chunk count, indexed documents
  GET  /api/documents   -> indexed source files (+ chunk counts)
  POST /api/upload       -> upload files, ingest them into the vector store
  POST /api/chat         -> stream an answer (Server-Sent Events)

Run:
    pip install -r requirements.txt
    ollama serve                       # in another terminal
    python server.py                   # then open http://localhost:8000

The chat stream reuses the same graph (and RAG `search_documents` tool) that
the text/voice REPLs use, so behaviour is identical across all front-ends.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse, Response
from langchain_core.messages import HumanMessage

from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger("server")

WEB_DIR = Path(__file__).parent / "web"

# Built once on startup and reused across sessions; the MemorySaver checkpointer
# keys conversation history by thread_id so one graph serves many browser tabs.
GRAPH = None

# Lazily-loaded Piper neural voice. PIPER_READY tells the UI whether to use the
# server's /api/tts (natural voice, works in any browser) or fall back to the
# browser's own speech engine. _TTS_LOCK serializes synthesis so two tabs don't
# both hammer the weak CPU (and starve Ollama) at once.
PIPER = None
PIPER_READY = False
_PIPER_TRIED = False
_TTS_LOCK = asyncio.Lock()


def _load_piper():
    """Load the configured Piper voice once. Returns the voice, or None if Piper
    isn't installed / the model is missing (UI then falls back to browser TTS).
    Attempted at most once per process — add the model and restart to retry.
    Blocking (ONNX disk load); always call via asyncio.to_thread, never on the loop."""
    global PIPER, PIPER_READY, _PIPER_TRIED
    if PIPER is not None:
        return PIPER
    if not cfg.piper_tts_enabled or _PIPER_TRIED:
        return None
    _PIPER_TRIED = True
    try:
        from piper import PiperVoice
        model = Path(cfg.piper_models_dir) / f"{cfg.piper_voice}.onnx"
        config = Path(str(model) + ".json")
        if not model.exists() or not config.exists():
            log.warning(
                "Piper model/config not found at %s — using browser TTS. Download it once with: "
                "python -m piper.download_voices %s", model, cfg.piper_voice,
            )
            return None
        PIPER = PiperVoice.load(str(model), use_cuda=cfg.piper_use_cuda)
        PIPER_READY = True
        log.info("Piper TTS ready (voice=%s)", cfg.piper_voice)
        return PIPER
    except Exception as e:
        log.warning("Piper TTS unavailable (%s) — using browser TTS.", e)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global GRAPH
    from agent.graph import build_graph
    from agent.llm import build_llm, prewarm

    log.info("Building agent graph...")
    GRAPH = build_graph()
    try:
        await prewarm(build_llm())
    except Exception as e:  # prewarm is best-effort
        log.warning("Prewarm skipped: %s", e)
    if cfg.piper_tts_enabled:  # warm the voice so the first reply isn't slow
        try:
            await asyncio.to_thread(_load_piper)
        except Exception as e:
            log.warning("Piper warm-up skipped: %s", e)
    log.info("Ready. Open http://localhost:8000")
    yield


app = FastAPI(title="Voice Document Q&A", lifespan=lifespan)


# ---------------------------------------------------------------- static page
@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


# --------------------------------------------------------------------- status
@app.get("/api/status")
async def status():
    from agent.rag.store import collection_size, list_sources

    ollama_ok = await _ollama_reachable()
    return JSONResponse(
        {
            "ollama_model": cfg.ollama_model,
            "embed_model": cfg.rag_embed_model,
            "ollama_reachable": ollama_ok,
            "rag_enabled": cfg.rag_enabled,
            "chunks": collection_size(),
            "documents": list_sources(),
            "tts": {
                "enabled": cfg.piper_tts_enabled,
                "ready": PIPER_READY,
                "voice": cfg.piper_voice,
            },
        }
    )


@app.get("/api/documents")
async def documents():
    from agent.rag.store import list_sources

    return JSONResponse({"documents": list_sources()})


async def _ollama_reachable() -> bool:
    try:
        import httpx

        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"{cfg.ollama_host}/api/tags")
            return r.status_code == 200
    except Exception:
        return False


# --------------------------------------------------------------------- upload
@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    from agent.rag.store import ingest_paths, collection_size, list_sources

    docs_dir = Path(cfg.rag_docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    skipped: list[str] = []
    for f in files:
        name = Path(f.filename or "").name
        if not name:
            continue
        dest = docs_dir / name
        try:
            data = await f.read()
            dest.write_bytes(data)
            saved.append(str(dest))
        except Exception as e:
            log.warning("Could not save %s: %s", name, e)
            skipped.append(name)

    if not saved:
        return JSONResponse(
            {"ok": False, "error": "No files were saved.", "skipped": skipped},
            status_code=400,
        )

    before = collection_size()
    try:
        # Ingestion is blocking (embeddings + disk) -> off the event loop.
        indexed = await asyncio.to_thread(ingest_paths, saved)
    except Exception as e:
        log.exception("Ingestion failed")
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
    after = collection_size()

    return JSONResponse(
        {
            "ok": True,
            "files": [Path(s).name for s in saved],
            "skipped": skipped,
            "indexed_chunks": indexed,
            "chunks_before": before,
            "chunks_after": after,
            "documents": list_sources(),
        }
    )


# --------------------------------------------------------------------- delete
@app.post("/api/delete")
async def delete_document(request: Request):
    from agent.rag.store import delete_source, collection_size, list_sources

    body = await request.json()
    name = Path(body.get("name") or "").name
    if not name:
        return JSONResponse({"ok": False, "error": "No document name given."}, status_code=400)

    removed = await asyncio.to_thread(delete_source, name)

    # Best-effort: remove the saved copy from the docs folder too.
    try:
        fp = Path(cfg.rag_docs_dir) / name
        if fp.exists():
            fp.unlink()
    except Exception as e:
        log.warning("Could not delete file %s: %s", name, e)

    return JSONResponse(
        {
            "ok": removed > 0,
            "name": name,
            "removed_chunks": removed,
            "chunks": collection_size(),
            "documents": list_sources(),
        }
    )


# ------------------------------------------------------------------------ tts
@app.post("/api/tts")
async def tts(request: Request):
    """Synthesize one chunk of text with the local Piper voice and return WAV.
    The browser plays the audio directly, so this works in any browser (incl.
    Brave) and stays fully local/private. 503 -> client falls back to browser TTS."""
    if not cfg.piper_tts_enabled:
        return Response(status_code=503)

    try:
        body = await request.json()
    except Exception:
        return Response(status_code=503)  # malformed body -> client falls back to browser TTS
    text = (body.get("text") or "").strip()
    if not text:
        return Response(status_code=204)

    def _synth(voice) -> bytes:
        import io
        import wave
        try:
            from piper.config import SynthesisConfig
            syn = SynthesisConfig(
                length_scale=cfg.piper_length_scale,
                noise_scale=cfg.piper_noise_scale,
                noise_w_scale=cfg.piper_noise_w,
            )
        except Exception:
            syn = None  # older piper / different field names -> use defaults
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            if syn is not None:
                voice.synthesize_wav(text, wf, syn_config=syn)
            else:
                voice.synthesize_wav(text, wf)
        return buf.getvalue()

    try:
        # Serialize + run off the event loop. BOTH the one-time (possibly
        # multi-second) model load and synthesis are CPU-bound; doing either on
        # the loop would freeze the SSE stream / status / Ollama proxying.
        async with _TTS_LOCK:
            voice = await asyncio.to_thread(_load_piper)
            if voice is None:
                return Response(status_code=503)
            wav = await asyncio.to_thread(_synth, voice)
    except Exception as e:
        log.warning("TTS synthesis failed: %s", e)
        return Response(status_code=503)

    return Response(content=wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------- chat
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
THINK_OPEN = re.compile(r"<think>")
THINK_CLOSE = re.compile(r"</think>")


def _sse(event_type: str, payload: dict) -> str:
    return f"data: {json.dumps({'type': event_type, **payload})}\n\n"


@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    message = (body.get("message") or "").strip()
    session_id = body.get("session_id") or "web-default"

    if not message:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    async def gen():
        config = {"configurable": {"thread_id": session_id}}
        raw = ""       # everything the model has emitted this turn
        emitted = ""   # what we've already forwarded (post think-strip)
        try:
            async for ev in GRAPH.astream_events(
                {"messages": [HumanMessage(content=message)]},
                config=config,
                version="v2",
            ):
                kind = ev["event"]

                if kind == "on_chat_model_stream":
                    chunk = ev["data"]["chunk"]
                    text = getattr(chunk, "content", "") or ""
                    if not text:
                        continue
                    raw += text
                    # Hold output back while a <think> block is still open.
                    if THINK_OPEN.search(raw) and not THINK_CLOSE.search(raw):
                        continue
                    cleaned = THINK_BLOCK.sub("", raw)
                    delta = cleaned[len(emitted):]
                    if delta:
                        emitted = cleaned
                        yield _sse("delta", {"text": delta})

                elif kind == "on_custom_event":
                    # Emitted by the RAG-first retrieve node in the graph.
                    name = ev.get("name", "")
                    data = ev.get("data") or {}
                    if name == "rag_status":
                        yield _sse("status", {"text": data.get("text", "Searching…")})
                    elif name == "rag_sources":
                        srcs = data.get("sources") or []
                        if srcs:
                            yield _sse("sources", {"sources": srcs})

                elif kind == "on_tool_start":
                    name = ev.get("name", "")
                    yield _sse("status", {"text": f"Running {name}…"})

            yield _sse("done", {})
        except Exception as e:
            log.exception("Chat stream failed")
            yield _sse("error", {"text": str(e)})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering so deltas flush live
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
