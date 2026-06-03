import asyncio
from typing import Dict, List

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except Exception:
    _TIKTOKEN_AVAILABLE = False


def _get_encoder():
    """Return tiktoken encoder or None if unavailable."""
    if _TIKTOKEN_AVAILABLE:
        try:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            pass
    return None


def _count_tokens_text(text: str, enc=None) -> int:
    if enc is not None:
        return len(enc.encode(text))
    return max(1, len(text) // 4)  # ~4 chars per token fallback


class TokenBufferedMemory:
    _MESSAGE_OVERHEAD: int = 4

    def __init__(self) -> None:
        self._messages: List[Dict[str, str]] = []
        self._lock = asyncio.Lock()
        self._enc = _get_encoder()  # None if tiktoken BPE file unavailable

    def _count_text_tokens(self, text: str) -> int:
        return _count_tokens_text(text, self._enc)

    def _message_tokens(self, message: Dict[str, str]) -> int:
        return (
            self._count_text_tokens(message["role"])
            + self._count_text_tokens(message["content"])
            + self._MESSAGE_OVERHEAD
        )

    def _total_tokens(self, messages: List[Dict[str, str]]) -> int:
        return sum(self._message_tokens(m) for m in messages)

    async def add_message(self, role: str, content: str) -> None:
        """Append a new message to the history (thread-safe)."""
        async with self._lock:
            self._messages.append({"role": role, "content": content})

    async def get_under_budget_history(
        self, max_tokens: int
    ) -> List[Dict[str, str]]:
        async with self._lock:
           
            history: List[Dict[str, str]] = list(self._messages)

            while self._total_tokens(history) > max_tokens:
                evict_index: int | None = None
                for i, msg in enumerate(history):
                    if msg["role"] != "system":
                        evict_index = i
                        break

                if evict_index is None:
                    break

                history.pop(evict_index)

            return history

    async def clear(self) -> None:
        async with self._lock:
            self._messages.clear()

    async def token_count(self) -> int:
        async with self._lock:
            return self._total_tokens(self._messages)


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
async def _demo() -> None:
    memory = TokenBufferedMemory()

    await memory.add_message("system", "You are a clinical assistant.")
    await memory.add_message("user", "Hello, I have a headache.")
    await memory.add_message("assistant", "I'm sorry to hear that. How long have you had it?")
    await memory.add_message("user", "About two days. I also feel nauseous.")
    await memory.add_message("assistant", "That combination can indicate several things. Are you sensitive to light?")
    await memory.add_message("user", "Yes, very much so.")

    total = await memory.token_count()
    print(f"Full history tokens: {total}")

    trimmed = await memory.get_under_budget_history(max_tokens=30)
    print(f"\nHistory under 30-token budget ({len(trimmed)} messages):")
    for m in trimmed:
        preview = m["content"][:50].replace("\n", " ")
        print(f"  [{m['role']:9s}] {preview!r}")


if __name__ == "__main__":
    asyncio.run(_demo())