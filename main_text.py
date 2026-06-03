"""Phase 1: text REPL. Run this first to validate the agent works.

Usage:
    ollama serve  # in another terminal
    ollama pull qwen-128k:latest
    pip install -U langgraph langchain langchain-ollama
    python main_text.py
"""
import asyncio
import logging
import time

from agent.llm import build_llm, prewarm
from agent.runner import AgentRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
# Silence httpx INFO chatter
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


async def main():
    log.info("Initializing...")
    llm = build_llm()
    await prewarm(llm)

    runner = AgentRunner(thread_id="repl-session")
    print("\n--- Voice Agent (text mode) ---")
    print("Type your message. Ctrl+C to quit.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_text:
            continue

        t0 = time.perf_counter()
        first_chunk = True
        print("Agent: ", end="", flush=True)

        try:
            async for chunk in runner.stream_response(user_text):
                if first_chunk:
                    ttft = (time.perf_counter() - t0) * 1000
                    log.info("Time to first chunk: %.0fms", ttft)
                    first_chunk = False
                print(chunk + " ", end="", flush=True)
                runner.mark_spoken(chunk)
        except Exception as e:
            print(f"\n[error: {e}]")

        print()


if __name__ == "__main__":
    asyncio.run(main())