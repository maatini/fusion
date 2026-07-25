"""Shared async concurrency helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence


async def gather_bounded[T, U](
    factory: Callable[[U], Awaitable[T]],
    items: Sequence[U],
    max_concurrency: int = 3,
) -> list[T]:
    """Run async tasks with a concurrency limit via semaphore.

    Args:
        factory: Async callable that processes a single item.
        items: List of items to process.
        max_concurrency: Maximum number of concurrent tasks.

    Returns:
        List of results in the same order as items.
    """
    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bounded(item: U) -> T:
        async with semaphore:
            return await factory(item)

    return list(await asyncio.gather(*[_bounded(item) for item in items]))
