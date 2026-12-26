"""Wire the call tracer to an ``AgentSession`` (only when TRACING_ENABLED).

Nothing here may break a call: client creation, every handler and the final flush are
guarded, and the Langfuse import happens only when tracing is on.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import uuid
from collections.abc import Callable, Set
from typing import Any

from livekit.agents import AgentSession

from praxis_telefon.config import Settings
from praxis_telefon.tracing.masking import Masker, NameRegistry, otel_hook
from praxis_telefon.tracing.provider import ProviderLog, install
from praxis_telefon.tracing.recorder import CallTracer

logger = logging.getLogger("praxis_telefon.tracing")

FLUSH_TIMEOUT_S = 5.0
CLIENT_TIMEOUT_S = 5  # per export request; the export runs on Langfuse's own thread
REQUIRED_ENV = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")

_registry = NameRegistry()
_masker = Masker(_registry)
_client_lock = threading.Lock()
_client: Any = None
_client_failed = False


def get_client() -> Any:
    """The process's Langfuse client, created once; None if it cannot be created."""
    global _client, _client_failed
    with _client_lock:
        if _client is not None or _client_failed:
            return _client
        try:
            if any(not os.environ.get(name) for name in REQUIRED_ENV):
                raise RuntimeError("LANGFUSE credentials missing")  # names only, no values
            from langfuse import Langfuse
            from langfuse.span_filter import is_langfuse_span

            _client = Langfuse(
                mask_otel_spans=otel_hook(_masker),
                should_export_span=is_langfuse_span,  # only our spans, no other OTel data
                timeout=CLIENT_TIMEOUT_S,
            )
        except Exception as exc:
            _client_failed = True
            logger.warning("tracing unavailable: client not created (%s)", type(exc).__name__)
        return _client


def call_id_of(ctx: Any) -> str:
    """The call's id: the LiveKit room SID (not the room name, which holds the caller's
    number for phone calls); a random id if the job has none (console)."""
    try:
        room_sid = ctx.job.room.sid
        if room_sid:
            return str(room_sid)
        if ctx.job.id:
            return str(ctx.job.id)
    except Exception:
        pass
    return uuid.uuid4().hex


def attach_tracing(
    session: Any,
    ctx: Any,
    settings: Settings,
    *,
    achieved: Callable[[], Set[str]] = frozenset,
) -> CallTracer | None:
    """Start tracing this call; None when tracing is off or unavailable. ``achieved``
    says what the call's tools did, for the outcome span."""
    if not settings.tracing_enabled:
        return None
    try:
        client = get_client()
        if client is None:
            return None
        from langfuse import Langfuse

        call_id = call_id_of(ctx)
        tracer = CallTracer(
            client,
            Langfuse.create_trace_id(seed=call_id),
            masker=_masker,
            registry=_registry,
            model=settings.llm_model,
            capture_content=settings.tracing_capture_content,
            call_id=call_id,
            stt_language=settings.stt_language,
        )
        if not tracer.enabled:
            return None
        _wire(session, tracer, achieved)

        async def shutdown(*_: Any) -> None:
            # LiveKit closes the session before this runs. If no "close" event came, the
            # session never started or did not close in time.
            tracer.record_outcome(achieved, failed=True)
            tracer.finish()
            try:
                await asyncio.wait_for(asyncio.to_thread(tracer.flush), FLUSH_TIMEOUT_S)
            except Exception as exc:  # timeout or failure: the call is over anyway
                logger.warning("tracing flush skipped (%s)", type(exc).__name__)

        ctx.add_shutdown_callback(shutdown)
        return tracer
    except Exception as exc:
        logger.warning("tracing not started (%s)", type(exc).__name__)
        return None


def _wire(
    session: AgentSession[Any],
    tracer: CallTracer,
    achieved: Callable[[], Set[str]],
) -> None:
    from livekit.agents import (
        CloseEvent,
        CloseReason,
        ConversationItemAddedEvent,
        ToolExecutionUpdatedEvent,
    )
    from livekit.agents.llm import ChatMessage

    @session.on("close")
    def _on_close(ev: CloseEvent) -> None:
        _guard(lambda: tracer.record_outcome(achieved, failed=ev.reason == CloseReason.ERROR))

    # LiveKit's component-level metrics events (the session-level one is deprecated).
    providers = ProviderLog()
    _guard(lambda: install(session.llm, providers))  # notes which provider served a request
    llm_on = getattr(session.llm, "on", None)  # a realtime model has no such event
    if llm_on is not None:
        llm_on("metrics_collected", lambda m: _guard(lambda: _llm_metrics(tracer, m, providers)))

    stt_on = getattr(getattr(session, "stt", None), "on", None)
    if stt_on is not None:
        stt_on("metrics_collected", lambda m: _guard(lambda: _stt_metrics(tracer, m)))
    tts_on = getattr(getattr(session, "tts", None), "on", None)
    if tts_on is not None:
        tts_on("metrics_collected", lambda m: _guard(lambda: _tts_metrics(tracer, m)))

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        def run() -> None:
            item = ev.item
            if isinstance(item, ChatMessage) and item.role == "user":
                tracer.caller_turn(
                    item.text_content or "", dict(item.metrics), item.transcript_confidence
                )

        _guard(run)

    @session.on("tool_execution_updated")
    def _on_tool(ev: ToolExecutionUpdatedEvent) -> None:
        def run() -> None:
            update = ev.update
            if update.type == "tool_call_started":
                call = update.function_call
                tracer.tool_started(call.call_id, call.name, call.arguments, ev.created_at)
            elif update.type == "tool_call_ended":
                tracer.tool_ended(update.call_id, update.status, update.message, ev.created_at)

        _guard(run)


def _llm_metrics(tracer: CallTracer, metrics: Any, providers: ProviderLog) -> None:
    if getattr(metrics, "type", "") == "llm_metrics":
        tracer.llm_call(metrics, provider=providers.pop(getattr(metrics, "request_id", None)))


def _stt_metrics(tracer: CallTracer, metrics: Any) -> None:
    if getattr(metrics, "type", "") == "stt_metrics":
        tracer.stt_usage(metrics)


def _tts_metrics(tracer: CallTracer, metrics: Any) -> None:
    if getattr(metrics, "type", "") == "tts_metrics":
        tracer.tts_call(metrics)


def _guard(action: Any) -> None:
    try:
        action()
    except Exception as exc:
        logger.warning("tracing handler failed (%s)", type(exc).__name__)
