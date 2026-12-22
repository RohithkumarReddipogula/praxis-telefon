"""Which OpenRouter provider served each LLM request (for the trace).

Why: the agent asks OpenRouter for the fastest provider (``sort: latency``) without
naming one, and each provider keeps its own prompt cache. In probes on 2026-12-22 requests
were served by Amazon Bedrock, "Claude Platform on AWS", Google and Anthropic; a switch
between them is a cache miss (about 10 times the input cost). OpenRouter names the
provider only in the response body (``provider`` in each chunk), which LiveKit reads
internally, so a thin tap on the stream notes it and passes every chunk on unchanged.

This sits on the call path, so it is built to be invisible: chunks and errors pass through
as they are, anything that goes wrong in the tap is swallowed, and a stream or client it
does not recognise is left alone. It reaches into two private things (the OpenAI
client's ``chat.completions.create`` and the stream's ``_iterator``); if a library update
changes them, the provider is simply missing from the trace.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any

logger = logging.getLogger("praxis_telefon.tracing")


class ProviderLog:
    """Provider per request id (OpenRouter's generation id, also LiveKit's ``request_id``).
    Bounded, thread-safe; an entry is taken once."""

    def __init__(self, limit: int = 32) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._providers: OrderedDict[str, str] = OrderedDict()

    def note(self, chunk: Any) -> None:
        extra = getattr(chunk, "model_extra", None) or {}
        provider, request_id = extra.get("provider"), getattr(chunk, "id", None)
        if not isinstance(provider, str) or not isinstance(request_id, str):
            return
        with self._lock:
            self._providers[request_id] = provider
            while len(self._providers) > self._limit:
                self._providers.popitem(last=False)

    def pop(self, request_id: str | None) -> str | None:
        with self._lock:
            return self._providers.pop(request_id, None) if request_id else None


class _Tap:
    """Wraps the stream's async iterator. Same chunks, same errors, same end."""

    def __init__(self, inner: Any, log: ProviderLog) -> None:
        self._inner, self._log = inner, log

    def __aiter__(self) -> _Tap:
        return self

    async def __anext__(self) -> Any:
        chunk = await self._inner.__anext__()  # errors and the end pass through untouched
        try:
            self._log.note(chunk)
        except Exception as exc:  # the tap must never change the stream
            logger.debug("provider tap failed (%s)", type(exc).__name__)
        return chunk

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close is not None:
            await close()


def tap_stream(stream: Any, log: ProviderLog) -> bool:
    """Put the tap on an OpenAI ``AsyncStream``; False (and untouched) if it is not one."""
    try:
        inner = getattr(stream, "_iterator", None)
        if inner is None or not hasattr(inner, "__anext__"):
            return False
        stream._iterator = _Tap(inner, log)
        return True
    except Exception:
        return False


def install(llm: Any, log: ProviderLog) -> bool:
    """Tap every stream the LLM's OpenAI client creates. False if the client is not shaped
    as expected (then nothing is changed)."""
    try:
        completions = llm._client.chat.completions
        original = completions.create
    except Exception:
        return False

    async def create(*args: Any, **kwargs: Any) -> Any:
        stream = await original(*args, **kwargs)  # the call itself is exactly the original
        tap_stream(stream, log)  # never raises
        return stream

    try:
        completions.create = create
    except Exception:
        return False
    return True
