import asyncio

from token_buffered_memory import (
    TokenBufferedMemory
)


async def main():

    memory = TokenBufferedMemory()

    await memory.add_message(
        "system",
        "You are a clinical assistant."
    )

    await memory.add_message(
        "user",
        "Hello"
    )

    await memory.add_message(
        "assistant",
        "Hi there."
    )

    await memory.add_message(
        "user",
        "Tell me about headaches."
    )

    history = (
        await memory
        .get_under_budget_history(
            max_tokens=20
        )
    )

    print(
        "\n=== MEMORY HISTORY ==="
    )

    for msg in history:
        print(msg)


asyncio.run(main())