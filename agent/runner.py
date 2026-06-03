"""Runner: turns user text into a stream of output tokens.

Key responsibilities:
  1. Stream LLM tokens as they're generated.
  2. Buffer into sentence-ish chunks for TTS.
  3. Strip any <think>...</think> blocks defensively (belt-and-suspenders
     for thinking models even though we disable thinking at the LLM level).
  4. Be cancellable mid-stream when the user interrupts.
  5. On interruption, persist only what was spoken back into state.
"""
import asyncio
import logging
import re
from typing import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage

from agent.graph import build_graph

log = logging.getLogger(__name__)

# Sentence-ish boundary for TTS chunking
SENTENCE_END = re.compile(r"[.!?,:;](?:\s|$)")

# Thinking-block defenses
THINK_OPEN = re.compile(r"<think>")
THINK_CLOSE = re.compile(r"</think>")
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class AgentRunner:
    def __init__(self, thread_id: str = "default"):
        self.graph = build_graph()
        self.thread_id = thread_id
        self._current_task: asyncio.Task | None = None
        self._spoken_so_far: str = ""

    @property
    def _config(self) -> dict:
        return {"configurable": {"thread_id": self.thread_id}}

    async def stream_response(self, user_text: str) -> AsyncIterator[str]:
        """Yield TTS-ready text chunks (roughly sentence-sized)."""
        self._spoken_so_far = ""
        buffer = ""

        try:
            async for event in self.graph.astream_events(
                {"messages": [HumanMessage(content=user_text)]},
                config=self._config,
                version="v2",
            ):
                kind = event["event"]

                if kind == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    text = chunk.content if hasattr(chunk, "content") else ""
                    if not text:
                        continue

                    buffer += text

                    # Strip any complete <think>...</think> blocks
                    buffer = THINK_BLOCK.sub("", buffer)

                    # If a <think> is open but not yet closed, hold off — don't flush partial reasoning
                    if THINK_OPEN.search(buffer) and not THINK_CLOSE.search(buffer):
                        continue

                    # Flush at sentence boundaries
                    while True:
                        match = SENTENCE_END.search(buffer)
                        if not match:
                            break
                        cut = match.end()
                        sentence = buffer[:cut].strip()
                        buffer = buffer[cut:]
                        if sentence:
                            yield sentence

                elif kind == "on_tool_start":
                    log.info("Tool call: %s input=%s", event["name"], event["data"].get("input"))
                elif kind == "on_tool_end":
                    log.info("Tool done: %s output=%s", event["name"], event["data"].get("output"))

            # Flush any remainder (strip residual think tags just in case)
            remainder = THINK_BLOCK.sub("", buffer).strip()
            if remainder:
                yield remainder

        except asyncio.CancelledError:
            log.info("Stream cancelled. Spoken: %r", self._spoken_so_far)
            await self._reconcile_interruption(user_text)
            raise

    def mark_spoken(self, text: str) -> None:
        """Voice layer calls this when a chunk has actually played through TTS."""
        self._spoken_so_far += text + " "

    async def _reconcile_interruption(self, user_text: str) -> None:
        """On interrupt, overwrite the assistant message with only what was spoken."""
        spoken = self._spoken_so_far.strip()
        if not spoken:
            return
        try:
            self.graph.update_state(
                self._config,
                {"messages": [AIMessage(content=spoken + " [interrupted]")]},
            )
        except Exception as e:
            log.warning("State reconciliation failed: %s", e)

    async def cancel(self) -> None:
        if self._current_task and not self._current_task.done():
            self._current_task.cancel()
            try:
                await self._current_task
            except asyncio.CancelledError:
                pass