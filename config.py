"""Central config. Tune latency knobs here."""
import os
from dataclasses import dataclass


@dataclass
class Config:
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_model: str = "qwen-128k:latest"

    temperature: float = 0.3
    num_predict: int = 1024   # max tokens generated per reply
    # Context window. Needs headroom for a long reply + retrieved RAG passages +
    # chat history, or the input gets silently truncated. Lower it (e.g. 4096)
    # if generation feels slow/heavy on a low-end machine.
    num_ctx: int = 8192

    # Voice layer (phase 2)
    whisper_model: str = os.getenv("WHISPER_MODEL", "small.en")
    whisper_device: str = os.getenv("WHISPER_DEVICE", "cpu")
    whisper_compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    vad_silence_ms: int = 500
    vad_speech_pad_ms: int = 100

    # Piper TTS
    #   en_US-libritts_r-medium : most natural-sounding general voice (recommended)
    #   en_US-amy-medium        : warm female
    #   en_US-ryan-high         : clean male, high quality
    #   en_US-lessac-medium     : older default, more robotic
    piper_voice: str = os.getenv("PIPER_VOICE", "en_US-ryan-high")
    piper_models_dir: str = os.getenv("PIPER_MODELS_DIR", "models/piper")
    piper_use_cuda: bool = os.getenv("PIPER_USE_CUDA", "false").lower() == "true"
    # length_scale < 1.0 = faster/snappier, > 1.0 = slower. 1.05 reads at a
    # calm, deliberate pace — easier to follow when answering questions about
    # documents.
    piper_length_scale: float = float(os.getenv("PIPER_LENGTH_SCALE", "1.05"))
    # noise_scale adds natural prosody variation. 0.667 is the Piper default;
    # bumping it slightly makes the voice less monotone.
    piper_noise_scale: float = float(os.getenv("PIPER_NOISE_SCALE", "0.75"))
    piper_noise_w: float = float(os.getenv("PIPER_NOISE_W", "0.85"))
    # Serve Piper-synthesized audio to the web UI via /api/tts (neural voice,
    # local & private, works in any browser incl. Brave). Falls back to the
    # browser's own speech engine if the model/package isn't installed.
    piper_tts_enabled: bool = os.getenv("PIPER_TTS_ENABLED", "true").lower() == "true"

    # RAG / document-search settings
    rag_enabled: bool = os.getenv("RAG_ENABLED", "true").lower() == "true"
    rag_docs_dir: str = os.getenv("RAG_DOCS_DIR", "docs")
    rag_persist_dir: str = os.getenv("RAG_PERSIST_DIR", "data/chroma_db")
    rag_collection: str = os.getenv("RAG_COLLECTION", "voice_docs")
    rag_embed_model: str = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
    rag_chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "700"))
    rag_chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
    rag_top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    rag_fetch_k: int = int(os.getenv("RAG_FETCH_K", "20"))  # candidates before MMR/rerank
    rag_dense_weight: float = float(os.getenv("RAG_DENSE_WEIGHT", "0.6"))
    rag_bm25_weight: float = float(os.getenv("RAG_BM25_WEIGHT", "0.4"))
    # Query expansion: ask the LLM to rewrite the user's voice query into N
    # paraphrases and search them all. Adds latency (~300-700ms) but
    # dramatically improves recall for short/imprecise voice transcripts.
    rag_query_expansion: bool = os.getenv("RAG_QUERY_EXPANSION", "true").lower() == "true"
    rag_query_expansion_n: int = int(os.getenv("RAG_QUERY_EXPANSION_N", "3"))

    enable_tracing: bool = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"


cfg = Config()