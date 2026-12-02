"""Python 3.8 compatibility helpers for the Windows 7 runtime.

The SMART_WIN7 port targets CPython 3.8.10 x64, so a few conveniences added in
later releases (``str.removeprefix``, ``zip(strict=...)``) are provided here with
the same observable behaviour.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator, Tuple, TypeVar

T = TypeVar("T")

__all__ = ["removeprefix", "removesuffix", "zip_strict"]


def removeprefix(text: str, prefix: str) -> str:
    """Return ``text`` without ``prefix`` when present (``str.removeprefix``)."""
    if prefix and text.startswith(prefix):
        return text[len(prefix) :]
    return text


def removesuffix(text: str, suffix: str) -> str:
    """Return ``text`` without ``suffix`` when present (``str.removesuffix``)."""
    if suffix and text.endswith(suffix):
        return text[: -len(suffix)]
    return text


def zip_strict(*iterables: Iterable[Any]) -> Iterator[Tuple[Any, ...]]:
    """Equivalent of ``zip(*iterables, strict=True)`` (Python 3.10+).

    Raises ``ValueError`` as soon as one iterator is exhausted before the
    others, instead of silently truncating to the shortest input.
    """
    sentinel = object()
    iterators = [iter(iterable) for iterable in iterables]
    while True:
        items = [next(iterator, sentinel) for iterator in iterators]
        if all(item is sentinel for item in items):
            return
        if any(item is sentinel for item in items):
            raise ValueError("zip() arguments have different lengths")
        yield tuple(items)
