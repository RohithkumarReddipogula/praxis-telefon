"""One Langfuse trace per call: spans for speech recognition, LLM calls and tool calls.

Hard rule: tracing never affects a call. Every public method catches everything, logs the
exception class only (never its text, which may hold data) and, after a failure in the
client, switches tracing off for the rest of the call. Without ``capture_content`` no
transcript, prompt, reply or tool argument is sent: only names, timings, token counts,
costs and outcome codes.

LiveKit reports an LLM or STT result after it has finished, and Langfuse cannot backdate a
span, so those spans are created at that moment and carry their real duration as
``latency_ms`` in the metadata. Tool spans run from the tool's start to its end.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Set
from typing import Any, Literal

from praxis_telefon.tracing.masking import Masker, NameRegistry

logger = logging.getLogger("praxis_telefon.tracing")

# The trace's name. Without it Langfuse takes a span's own name, so a call showed up as
# "call", "llm" or "stt".
TRACE_NAME = "praxis-telefon"

# How a call ended, the only field of its "outcome" span.
Outcome = Literal[
    "booked", "cancelled", "message_taken", "info_given", "handover", "abandoned", "error"
]

# USD per million tokens: (input, cache read, cache write, output). Same source as
# eval/leak_report.PRICES (OpenRouter listing, 2026-11-06); src does not import eval.
# An unknown model gets no cost from us; Langfuse may infer one from its own price list.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "anthropic/claude-haiku-5.5": (0.10, 0.01, 0.125, 0.50),
}


def cost_details(
    model: str | None, prompt: int, cached: int, written: int, completion: int
) -> dict[str, float] | None:
    prices = PRICES.get(model or "")
    if prices is None:
        return None
    p_in, p_read, p_write, p_out = prices
    fresh = max(0, prompt - cached - written)
    input_usd = (fresh * p_in + cached * p_read + written * p_write) / 1_000_000
    output_usd = completion * p_out / 1_000_000
    return {"input": input_usd, "output": output_usd, "total": input_usd + output_usd}


def call_outcome(achieved: Set[str], *, handed_over: bool, failed: bool) -> Outcome:
    """One label per call; the first that applies wins: error, handover, booked,
    cancelled, message_taken, info_given, abandoned."""
    if failed:
        return "error"
    if handed_over:
        return "handover"
    if "booked" in achieved:
        return "booked"
    if "cancelled" in achieved:
        return "cancelled"
    if "message_taken" in achieved:
        return "message_taken"
    if "info_given" in achieved:
        return "info_given"
    return "abandoned"


def _ms(seconds: Any) -> float | None:
    if isinstance(seconds, int | float) and not isinstance(seconds, bool) and seconds >= 0:
        return round(float(seconds) * 1000, 1)
    return None


class CallTracer:
    """``client`` is a ``langfuse.Langfuse``; tests pass a fake with the same methods."""

    def __init__(
        self,
        client: Any,
        trace_id: str,
        *,
        masker: Masker,
        registry: NameRegistry,
        model: str,
        capture_content: bool = False,
        call_id: str = "",
    ) -> None:
        self._client = client
        self._trace_id = trace_id
        self._masker = masker
        self._registry = registry
        self._model = model
        self._capture = capture_content
        self._enabled = True
        self._root: Any = None
        self._tools: dict[str, tuple[Any, float]] = {}
        self._handed_over = False
        self._failed = False
        self._outcome_recorded = False
        self._safely(lambda: self._start(call_id), "start")

    @property
    def enabled(self) -> bool:
        return self._enabled

    # --- internals ---------------------------------------------------------------------

    def _safely(self, action: Callable[[], None], what: str) -> None:
        if not self._enabled:
            return
        try:
            action()
        except Exception as exc:  # tracing must never break a call
            self._enabled = False
            logger.warning("tracing off for this call: %s failed (%s)", what, type(exc).__name__)

    def _observe(self, parent: Any, **kwargs: Any) -> Any:
        """Start a span under ``parent`` (the client or the root span), with the trace name.
        Every span needs it: Langfuse reads trace attributes from each observation."""
        from langfuse import propagate_attributes  # only imported when tracing is on

        with propagate_attributes(trace_name=TRACE_NAME):
            return parent.start_observation(**kwargs)

    def _start(self, call_id: str) -> None:
        self._root = self._observe(
            self._client,
            trace_context={"trace_id": self._trace_id},
            name="call",
            as_type="span",
            metadata={"call_id": call_id, "content_captured": self._capture},
        )
        # Ended at once: Langfuse sends a span only when it ends, and a call that is cut
        # off (Ctrl+C, hang-up) may never reach the shutdown. Children still attach to it.
        self._root.end()

    def _text(self, value: str) -> Any:
        return self._masker.text(value, self._trace_id)

    # --- events ------------------------------------------------------------------------

    def caller_turn(
        self,
        text: str,
        metrics: Mapping[str, Any],
        confidence: float | None = None,
    ) -> None:
        """One speech-recognition span per caller turn (from the user's chat message)."""

        def run() -> None:
            self._registry.learn(self._trace_id, [text])  # before any text is sent
            meta: dict[str, Any] = {
                "latency_ms": _ms(metrics.get("transcription_delay")),
                "end_of_turn_delay_ms": _ms(metrics.get("end_of_turn_delay")),
                "speech_ms": _ms(
                    (metrics.get("stopped_speaking_at") or 0)
                    - (metrics.get("started_speaking_at") or 0)
                ),
                "confidence": confidence,
            }
            span = self._observe(
                self._root,
                name="stt",
                as_type="span",
                metadata=meta,
                output=self._text(text) if self._capture else None,
            )
            span.end()

        self._safely(run, "stt span")

    def llm_call(
        self, metrics: Any, reply_text: str | None = None, provider: str | None = None
    ) -> None:
        """One generation span per LLM request (LiveKit ``LLMMetrics``)."""

        def run() -> None:
            meta_model = getattr(getattr(metrics, "metadata", None), "model_name", None)
            model = meta_model or self._model
            prompt, completion = int(metrics.prompt_tokens), int(metrics.completion_tokens)
            cached = int(metrics.prompt_cached_tokens)
            written = int(getattr(metrics, "cache_creation_tokens", 0))
            usage = {
                "input": prompt,
                "output": completion,
                "total": prompt + completion,
                "cache_read_input_tokens": cached,
                "cache_creation_input_tokens": written,
                "reasoning_tokens": int(getattr(metrics, "reasoning_tokens", 0)),
            }
            meta: dict[str, Any] = {
                "latency_ms": _ms(metrics.duration),
                "ttft_ms": _ms(metrics.ttft) if metrics.ttft >= 0 else None,
                "cancelled": bool(metrics.cancelled),
            }
            if provider:
                meta["provider"] = provider  # who served it: each provider has its own cache
            span = self._observe(
                self._root,
                name="llm",
                as_type="generation",
                model=model,
                usage_details=usage,
                cost_details=cost_details(model, prompt, cached, written, completion),
                metadata=meta,
                output=self._text(reply_text) if self._capture and reply_text else None,
            )
            span.end()

        self._safely(run, "llm span")

    def tool_started(self, call_id: str, name: str, arguments: str, now: float) -> None:
        def run() -> None:
            masked_args = (
                self._masker.json_text(arguments, self._trace_id) if self._capture else None
            )
            span = self._observe(
                self._root,
                name=f"tool:{name}",
                as_type="tool",
                input=masked_args,
                metadata={"tool": name},
            )
            self._tools[call_id] = (span, now)

        self._safely(run, "tool span")

    def tool_ended(self, call_id: str, status: str, message: str | None, now: float) -> None:
        def run() -> None:
            entry = self._tools.pop(call_id, None)
            if entry is None:
                return
            span, started = entry
            span.update(
                metadata={"latency_ms": _ms(now - started), "status": status},
                level="ERROR" if status == "error" else "DEFAULT",
                output=self._text(message) if self._capture and message else None,
            )
            span.end()

        self._safely(run, "tool span end")

    def handover(self, reason: str) -> None:
        """Mark that the call was handed over to a human. ``reason`` is a fixed label
        (``safety.call_state.HandoverReason``), never anything the caller said."""

        def run() -> None:
            self._handed_over = True
            span = self._observe(
                self._root, name="handover", as_type="span", metadata={"reason": reason}
            )
            span.end()

        self._safely(run, "handover span")

    def call_failed(self) -> None:
        """The call cannot go on; its outcome will be "error"."""
        self._failed = True

    def record_outcome(self, achieved: Callable[[], Set[str]], *, failed: bool = False) -> None:
        """One "outcome" span at the end of the call (the root span ended at the start).
        ``achieved``: what the tools did (``ToolService.achieved``). Only the first call
        records; later ones do nothing."""

        def run() -> None:
            if self._outcome_recorded:
                return
            self._outcome_recorded = True
            outcome = call_outcome(
                achieved(), handed_over=self._handed_over, failed=failed or self._failed
            )
            span = self._observe(
                self._root, name="outcome", as_type="span", metadata={"outcome": outcome}
            )
            span.end()

        self._safely(run, "outcome span")

    def finish(self) -> None:
        """End open tool spans, then forget the call's names. The root span was ended at the
        start (see ``_start``), so the call's length is not recorded."""

        def run() -> None:
            for span, _ in self._tools.values():
                span.end()
            self._tools.clear()

        self._safely(run, "finish")
        self._registry.forget(self._trace_id)

    def flush(self) -> None:
        self._safely(self._client.flush, "flush")
