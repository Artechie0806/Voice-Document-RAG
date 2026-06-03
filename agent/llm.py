"""ChatOllama wrapper with latency-tuned settings.

Critical fix for Qwen3.5: reasoning=False disables thinking mode.
With thinking on, the model wraps reasoning in <think>...</think> blocks
which would (a) add 1-3s of latency and (b) never reach the user as speech.
"""
import asyncio
import logging
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

from config import cfg
from agent.tools import TOOLS

log = logging.getLogger(__name__)


def build_llm() -> ChatOllama:
    """Build the ChatOllama client with latency-tuned settings."""
    try:
        # Preferred path: newer langchain-ollama supports reasoning kwarg
        llm = ChatOllama(
            model=cfg.ollama_model,
            base_url=cfg.ollama_host,
            temperature=cfg.temperature,
            num_predict=cfg.num_predict,
            streaming=True,
            num_ctx=cfg.num_ctx,
            num_thread=8,
            stop=["\nUser:", "\nHuman:"],
            reasoning=False,  # disable Qwen3.5 thinking
        )
    except TypeError:
        # Fallback for older langchain-ollama: pass via model_kwargs
        log.warning("langchain-ollama doesn't support reasoning kwarg; using model_kwargs fallback")
        llm = ChatOllama(
            model=cfg.ollama_model,
            base_url=cfg.ollama_host,
            temperature=cfg.temperature,
            num_predict=cfg.num_predict,
            streaming=True,
            num_ctx=cfg.num_ctx,
            num_thread=8,
            stop=["\nUser:", "\nHuman:"],
            model_kwargs={"think": False},
        )

    return llm


async def prewarm(llm: ChatOllama) -> None:
    """Force model into VRAM with a dummy generation. Saves ~1-3s on first turn."""
    log.info("Prewarming Ollama model: %s", cfg.ollama_model)
    try:
        try:
            raw = ChatOllama(
                model=cfg.ollama_model,
                base_url=cfg.ollama_host,
                num_predict=1,
                reasoning=False,
            )
        except TypeError:
            raw = ChatOllama(
                model=cfg.ollama_model,
                base_url=cfg.ollama_host,
                num_predict=1,
                model_kwargs={"think": False},
            )
        await raw.ainvoke([HumanMessage(content="hi")])
        log.info("Prewarm complete")
    except Exception as e:
        log.warning("Prewarm failed (continuing anyway): %s", e)