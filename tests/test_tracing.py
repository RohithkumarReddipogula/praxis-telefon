"""Langfuse tracing (offline): flag, masking, spans, and that a failure never breaks a call."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from langfuse.types import OtelSpanIdentifier
from livekit import rtc
from livekit.agents import Agent, AgentSession, CloseEvent, CloseReason, ModelSettings, llm
from livekit.agents.metrics import STTMetrics, TTSMetrics
from livekit.agents.metrics.base import Metadata
from livekit.plugins import openai

from praxis_telefon.agent.main import attach_failure_guard, attach_handover_report
from praxis_telefon.agent.receptionist import Receptionist
from praxis_telefon.agent.tool_service import ToolService
from praxis_telefon.config import Settings
from praxis_telefon.safety.messages import FIXED_MESSAGES
from praxis_telefon.tools.errors import SlotNotOffered
from praxis_telefon.tracing import attach as attach_mod
from praxis_telefon.tracing import speech_rates
from praxis_telefon.tracing.attach import attach_tracing, call_id_of
from praxis_telefon.tracing.masking import MASK, Masker, NameRegistry, otel_hook
from praxis_telefon.tracing.recorder import CallTracer, cost_details
from tests.conftest import NOW

TRACE = "a" * 32
NAME = "Erika Mustermann"


class FakeSpan:
    def __init__(self, kind: str, kwargs: dict[str, Any], log: list[FakeSpan]) -> None:
        self.kind, self.kwargs, self.ended = kind, kwargs, False
        self.updates: list[dict[str, Any]] = []
        self.log = log
        log.append(self)

    def start_observation(self, **kwargs: Any) -> FakeSpan:
        return FakeSpan("child", kwargs, self.log)

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)

    def end(self) -> None:
        self.ended = True


class FakeClient:
    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []
        self.flushed = False

    def start_observation(self, **kwargs: Any) -> FakeSpan:
        return FakeSpan("root", kwargs, self.spans)

    def flush(self) -> None:
        self.flushed = True


class BrokenClient:
    def start_observation(self, **kwargs: Any) -> Any:
        raise RuntimeError("langfuse is down: secret detail")

    def flush(self) -> None:
        raise RuntimeError("down")


def make(
    client: Any, *, capture: bool = False, stt_language: str = "de"
) -> tuple[CallTracer, Masker, NameRegistry]:
    registry = NameRegistry()
    masker = Masker(registry)
    tracer = CallTracer(
        client,
        TRACE,
        masker=masker,
        registry=registry,
        model="anthropic/claude-haiku-5.5",
        capture_content=capture,
        call_id="RM_test",
        stt_language=stt_language,
    )
    return tracer, masker, registry


def llm_metrics(**over: Any) -> Any:
    base: dict[str, Any] = {
        "type": "llm_metrics",
        "duration": 1.2,
        "ttft": 0.8,
        "cancelled": False,
        "prompt_tokens": 1000,
        "prompt_cached_tokens": 800,
        "cache_creation_tokens": 0,
        "completion_tokens": 40,
        "reasoning_tokens": 5,
        "metadata": SimpleNamespace(model_name="anthropic/claude-haiku-5.5"),
    }
    return SimpleNamespace(**{**base, **over})


def settings(**over: Any) -> Settings:
    base = {
        "LLM_PROVIDER": "openrouter",
        "LLM_API_KEY": "k",
        "LLM_MODEL": "m",
        "DEEPGRAM_API_KEY": "k",
        "ELEVENLABS_API_KEY": "k",
        "ELEVENLABS_VOICE_ID": "v",
        **over,
    }
    return Settings.from_env(base)


# --- flag ------------------------------------------------------------------------------


def test_tracing_is_off_by_default_and_creates_no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom() -> Any:
        raise AssertionError("client must not be created when tracing is off")

    monkeypatch.setattr(attach_mod, "get_client", boom)
    s = settings()
    assert s.tracing_enabled is False and s.tracing_capture_content is False
    assert attach_tracing(object(), object(), s) is None


def test_flags_are_read_from_the_environment() -> None:
    s = settings(TRACING_ENABLED="true", TRACING_CAPTURE_CONTENT="1")
    assert s.tracing_enabled and s.tracing_capture_content


def test_missing_credentials_switch_tracing_off_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(attach_mod, "_client", None)
    monkeypatch.setattr(attach_mod, "_client_failed", False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    ctx = SimpleNamespace(add_shutdown_callback=lambda cb: None)
    assert attach_tracing(object(), ctx, settings(TRACING_ENABLED="true")) is None


def test_call_id_is_the_room_sid_not_the_room_name() -> None:
    ctx = SimpleNamespace(
        job=SimpleNamespace(id="AJ_1", room=SimpleNamespace(sid="RM_abc", name="call-+4930")),
    )
    assert call_id_of(ctx) == "RM_abc"
    assert call_id_of(object())  # no job: a random id, never an exception


def test_trace_id_is_derived_from_the_call_id() -> None:
    from langfuse import Langfuse

    a = Langfuse.create_trace_id(seed="RM_abc")
    assert a == Langfuse.create_trace_id(seed="RM_abc")
    assert a != Langfuse.create_trace_id(seed="RM_other")
    assert len(a) == 32


# --- spans -----------------------------------------------------------------------------


def test_trace_has_stt_llm_and_tool_spans_with_latency() -> None:
    client = FakeClient()
    tracer, _, _ = make(client)
    tracer.caller_turn("Hallo", {"transcription_delay": 0.25, "end_of_turn_delay": 0.4}, 0.9)
    tracer.llm_call(llm_metrics())
    tracer.tool_started("c1", "find_slots", "{}", 10.0)
    tracer.tool_ended("c1", "done", "ok", 10.35)
    tracer.finish()
    root, stt, llm, tool = client.spans
    assert root.kwargs["trace_context"] == {"trace_id": TRACE}
    assert stt.kwargs["name"] == "stt" and stt.kwargs["metadata"]["latency_ms"] == 250.0
    assert llm.kwargs["as_type"] == "generation"
    assert llm.kwargs["metadata"]["latency_ms"] == 1200.0
    assert llm.kwargs["usage_details"]["input"] == 1000
    assert llm.kwargs["usage_details"]["output"] == 40
    assert llm.kwargs["cost_details"]["total"] > 0
    assert tool.kwargs["name"] == "tool:find_slots"
    assert tool.updates[0]["metadata"]["latency_ms"] == 350.0
    assert all(s.ended for s in client.spans)


def test_cost_uses_cache_prices_and_unknown_model_has_none() -> None:
    cost = cost_details("anthropic/claude-haiku-5.5", 1000, 800, 0, 40)
    assert cost is not None
    expected_in = (200 * 0.10 + 800 * 0.01) / 1e6
    assert cost["input"] == pytest.approx(expected_in)
    assert cost["output"] == pytest.approx(40 * 0.50 / 1e6)
    assert cost_details("other/model", 1, 0, 0, 1) is None


def test_no_text_is_sent_without_capture_content() -> None:
    client = FakeClient()
    tracer, _, _ = make(client)
    tracer.caller_turn(f"Hier ist {NAME}, geboren am 12.03.1980", {}, None)
    tracer.llm_call(llm_metrics(), reply_text="Guten Tag Frau Mustermann")
    tracer.tool_started("c1", "book", json.dumps({"patient_name": NAME}), 1.0)
    tracer.tool_ended("c1", "done", f"Gebucht fuer {NAME}", 2.0)
    tracer.finish()
    blob = json.dumps([(s.kwargs, s.updates) for s in client.spans], default=str)
    assert "Mustermann" not in blob and "1980" not in blob and "Guten Tag" not in blob
    assert all(s.kwargs.get("input") is None for s in client.spans)


def test_with_capture_content_names_and_birth_dates_are_masked() -> None:
    client = FakeClient()
    tracer, _, _ = make(client, capture=True)
    tracer.caller_turn(f"Hier ist {NAME}, geboren am 12.03.1980", {}, None)
    tracer.llm_call(llm_metrics(), reply_text=f"Guten Tag, {NAME}.")
    args = json.dumps({"patient_name": NAME, "date_of_birth": "1980-03-12", "slot_id": 4})
    tracer.tool_started("c1", "book", args, 1.0)
    tracer.tool_ended("c1", "done", f"Termin fuer {NAME} am 1980-03-12 gebucht", 2.0)
    tracer.finish()
    blob = json.dumps([(s.kwargs, s.updates) for s in client.spans], default=str)
    assert "Mustermann" not in blob and "Erika" not in blob
    assert "1980" not in blob and "12.03" not in blob
    assert '\\"slot_id\\": 4' in blob  # non-personal arguments stay


@pytest.mark.parametrize(
    "text",
    [
        "geboren am 12.03.1980",
        "mein Geburtsdatum ist der zwölfte März neunzehnhundertachtzig",
        "born on March 12th, 1980",
        "am 12. März 1980",
        "1980-03-12",
        "12/3/80",
        "Rufnummer 030 23125 456",
    ],
)
def test_dates_of_birth_and_numbers_are_masked(text: str) -> None:
    out = Masker(NameRegistry()).text(text)
    assert not any(ch.isdigit() for ch in out), out
    assert "zwölfte" not in out and "neunzehnhundert" not in out


def test_masker_falls_back_to_mask_when_it_fails() -> None:
    class Exploding:
        def __iter__(self) -> Any:
            raise RuntimeError("boom")

    class BadRegistry(NameRegistry):
        def names(self, trace_id: str | None) -> frozenset[str]:
            raise RuntimeError("boom")

    assert Masker(BadRegistry()).value("Erika Mustermann") == MASK


def test_names_are_forgotten_after_the_call() -> None:
    client = FakeClient()
    tracer, masker, registry = make(client, capture=True)
    tracer.caller_turn(f"Hier ist {NAME}", {}, None)
    assert "erika" in registry.names(TRACE)
    tracer.finish()
    assert not registry.names(TRACE)
    assert masker.text("Erika") == "Erika"


def test_export_hook_masks_string_attributes_and_survives_bad_spans() -> None:
    registry = NameRegistry()
    registry.learn(TRACE, [f"Hier ist {NAME}"])
    hook = otel_hook(Masker(registry))
    ident = OtelSpanIdentifier(TRACE, "1" * 16)
    bad = OtelSpanIdentifier(TRACE, "2" * 16)

    class Broken:
        def items(self) -> Any:
            raise RuntimeError("boom")

        def __iter__(self) -> Any:
            return iter(["langfuse.observation.input", "other"])

    spans = {
        ident: SimpleNamespace(
            attributes={"langfuse.observation.output": "Hallo Erika, geboren am 12.03.1980"}
        ),
        bad: SimpleNamespace(attributes=Broken()),
    }
    result = hook(params=SimpleNamespace(spans=spans))
    patch = result.span_patches[ident]
    assert "Erika" not in patch.set_attributes["langfuse.observation.output"]
    assert "1980" not in patch.set_attributes["langfuse.observation.output"]
    assert result.span_patches[bad].set_attributes == {"masking.failed": True}
    assert "langfuse.observation.input" in result.span_patches[bad].delete_attributes


# --- failures never break a call -------------------------------------------------------


def test_a_failing_client_never_raises_and_turns_tracing_off() -> None:
    tracer, _, _ = make(BrokenClient())
    assert tracer.enabled is False
    tracer.caller_turn("Hallo", {}, None)
    tracer.llm_call(llm_metrics())
    tracer.tool_started("c", "find_slots", "{}", 0.0)
    tracer.tool_ended("c", "done", None, 1.0)
    tracer.finish()
    tracer.flush()


def test_a_failure_logs_the_exception_class_only(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="praxis_telefon.tracing"):
        make(BrokenClient())
    assert "RuntimeError" in caplog.text
    assert "secret detail" not in caplog.text


def test_malformed_events_do_not_raise() -> None:
    client = FakeClient()
    tracer, _, _ = make(client)
    tracer.llm_call(SimpleNamespace())  # no fields at all
    tracer.tool_ended("never-started", "done", None, 1.0)
    assert tracer.enabled is False  # the broken event switched it off, quietly


def test_shutdown_flush_timeout_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import time

    client = FakeClient()
    client.flush = lambda: time.sleep(0.3)  # type: ignore[method-assign]
    monkeypatch.setattr(attach_mod, "get_client", lambda: client)
    monkeypatch.setattr(attach_mod, "FLUSH_TIMEOUT_S", 0.05)
    callbacks: list[Any] = []
    ctx = SimpleNamespace(add_shutdown_callback=callbacks.append, job=None)
    session = SimpleNamespace(llm=None, on=lambda name: lambda fn: fn)
    tracer = attach_tracing(session, ctx, settings(TRACING_ENABLED="true"))
    assert tracer is not None
    asyncio.run(callbacks[0]())  # must not raise


# --- bugs found in the first real console call (2026-12-22) ---------------------------


def test_export_masking_leaves_numeric_attributes_alone() -> None:
    """Bug: the phone-number rule masked digit runs in the cost JSON ("0.000072935" became
    "0.[number]"), Langfuse could not read it and dropped the cost of 9 of 10 LLM spans."""
    hook = otel_hook(Masker(NameRegistry()))
    ident = OtelSpanIdentifier(TRACE, "1" * 16)
    attributes = {
        "langfuse.observation.cost_details": '{"input": 0.000072935, "output": 0.0000235}',
        "langfuse.observation.usage_details": '{"input": 6451, "total": 123456789012}',
        "langfuse.observation.model.name": "anthropic/claude-haiku-5.5",
        "langfuse.observation.output": "Rufnummer 030 23125 456",
    }
    result = hook(params=SimpleNamespace(spans={ident: SimpleNamespace(attributes=attributes)}))
    changed = result.span_patches[ident].set_attributes
    assert set(changed) == {"langfuse.observation.output"}  # only the text attribute
    assert "[number]" in changed["langfuse.observation.output"]


def test_root_span_is_sent_when_the_call_starts_not_at_shutdown() -> None:
    """Bug: the root "call" span was ended only at shutdown; a Ctrl+C killed the process
    before that, so none of the three traces had it (no call id, no flags)."""
    client = FakeClient()
    tracer, _, _ = make(client)
    root = client.spans[0]
    assert root.ended  # exported although finish() was never called
    assert root.kwargs["metadata"]["call_id"] == "RM_test"
    tracer.caller_turn("Hallo", {}, None)  # children still attach to the ended root
    assert client.spans[1].kind == "child"


# --- provider of each LLM request (cache misses: sort=latency switches providers) ------


class FakeChunk:
    def __init__(self, id: str, provider: str | None) -> None:
        self.id = id
        self.model_extra = {"provider": provider} if provider is not None else {}


class FakeStream:
    """Stands in for openai's AsyncStream: an async iterator in ``_iterator``."""

    def __init__(self, chunks: list[Any], fail_at: int | None = None) -> None:
        self._chunks, self._fail_at = chunks, fail_at
        self._iterator = self._gen()
        self.closed = False

    async def _gen(self) -> Any:
        for i, chunk in enumerate(self._chunks):
            if i == self._fail_at:
                raise ConnectionError("stream broke")
            yield chunk

    def __aiter__(self) -> Any:
        return self._iterator

    async def close(self) -> None:
        self.closed = True


async def drain(stream: Any) -> list[Any]:
    return [chunk async for chunk in stream]


def test_tap_passes_chunks_through_unchanged_and_records_the_provider() -> None:
    import asyncio

    from praxis_telefon.tracing.provider import ProviderLog, tap_stream

    log = ProviderLog()
    chunks = [FakeChunk("gen-1", "Amazon Bedrock"), FakeChunk("gen-1", None)]
    stream = FakeStream(chunks)
    assert tap_stream(stream, log) is True
    assert asyncio.run(drain(stream)) == chunks  # same objects, same order
    assert log.pop("gen-1") == "Amazon Bedrock"
    assert log.pop("gen-1") is None  # taken once


def test_tap_never_changes_what_the_consumer_sees_when_recording_fails() -> None:
    import asyncio

    from praxis_telefon.tracing.provider import ProviderLog, tap_stream

    class Exploding(ProviderLog):
        def note(self, chunk: Any) -> None:
            raise RuntimeError("boom")

    chunks = [FakeChunk("g", "Google")]
    stream = FakeStream(chunks)
    tap_stream(stream, Exploding())
    assert asyncio.run(drain(stream)) == chunks


def test_tap_passes_stream_errors_on_to_the_consumer() -> None:
    import asyncio

    from praxis_telefon.tracing.provider import ProviderLog, tap_stream

    stream = FakeStream([FakeChunk("g", "Google"), FakeChunk("g", None)], fail_at=1)
    tap_stream(stream, ProviderLog())
    with pytest.raises(ConnectionError):
        asyncio.run(drain(stream))


def test_tap_skips_a_stream_it_does_not_recognise() -> None:
    from praxis_telefon.tracing.provider import ProviderLog, tap_stream

    assert tap_stream(object(), ProviderLog()) is False


def test_install_wraps_create_and_returns_the_same_stream_object() -> None:
    import asyncio

    from praxis_telefon.tracing.provider import ProviderLog, install

    stream = FakeStream([FakeChunk("gen-9", "Anthropic")])

    class Completions:
        async def create(self, *args: Any, **kwargs: Any) -> Any:
            assert kwargs == {"model": "m"}  # arguments are passed on untouched
            return stream

    completions = Completions()
    llm = SimpleNamespace(_client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    log = ProviderLog()
    assert install(llm, log) is True

    async def run() -> Any:
        got = await completions.create(model="m")
        await drain(got)
        return got

    assert asyncio.run(run()) is stream
    assert log.pop("gen-9") == "Anthropic"


def test_install_is_a_noop_for_a_llm_without_a_client() -> None:
    from praxis_telefon.tracing.provider import ProviderLog, install

    assert install(object(), ProviderLog()) is False
    assert install(SimpleNamespace(_client=None), ProviderLog()) is False


def test_llm_span_carries_the_provider_when_known() -> None:
    client = FakeClient()
    tracer, _, _ = make(client)
    tracer.llm_call(llm_metrics(), provider="Amazon Bedrock")
    tracer.llm_call(llm_metrics())
    llm_spans = [s for s in client.spans if s.kwargs.get("name") == "llm"]
    assert llm_spans[0].kwargs["metadata"]["provider"] == "Amazon Bedrock"
    assert "provider" not in llm_spans[1].kwargs["metadata"]


def test_provider_log_is_bounded() -> None:
    from praxis_telefon.tracing.provider import ProviderLog

    log = ProviderLog(limit=3)
    for i in range(10):
        log.note(FakeChunk(f"g{i}", "P"))
    assert log.pop("g0") is None and log.pop("g9") == "P"


def test_every_span_sets_the_same_trace_name_and_keeps_its_own_name() -> None:
    """Bug: no trace name was set, so each span gave the trace its own span name and a call
    showed up as "call", "llm" or "stt", depending on which observation was read first."""
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()  # the real SDK, nothing leaves the process
    client = Langfuse(
        public_key="pk-lf-trace-name-test",
        secret_key="sk-lf-test",
        base_url="http://localhost:9",
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
    )
    tracer, _, _ = make(client)
    tracer.caller_turn("Hallo", {}, None)
    tracer.llm_call(llm_metrics())
    tracer.tool_started("c1", "find_slots", "{}", 1.0)
    tracer.tool_ended("c1", "done", "ok", 2.0)
    tracer.finish()
    client.flush()

    spans = exporter.get_finished_spans()
    assert sorted(s.name for s in spans) == ["call", "llm", "stt", "tool:find_slots"]
    names = {s.name: (s.attributes or {}).get("langfuse.trace.name") for s in spans}
    assert names == dict.fromkeys(names, "praxis-telefon")
    client.shutdown()


# --- handovers to a human leave a marker on the trace ----------------------------------


class HandoverCall:
    """A real text-mode AgentSession with the real agent and tracer; fake LLM and Langfuse."""

    def __init__(self, conn: sqlite3.Connection, client: Any, monkeypatch: pytest.MonkeyPatch):
        async def node(*_: Any) -> Any:
            yield "Gern."

        monkeypatch.setattr(Agent.default, "llm_node", node)
        self.client = client
        self.tracer, _, _ = make(client, capture=True)
        self.agent = Receptionist(ToolService(conn, lambda: NOW), on_handover=self.tracer.handover)

    def run(self, *lines: str) -> list[str]:
        """Say the caller's lines; returns the agent's replies."""

        async def go() -> list[str]:
            async with inference_llm() as model, AgentSession[None](llm=model) as session:
                attach_handover_report(session, self.agent)
                await session.start(self.agent)
                for line in lines:
                    await session.run(user_input=line)
                return [
                    item.text_content or ""
                    for item in session.history.items
                    if isinstance(item, llm.ChatMessage) and item.role == "assistant"
                ]

        return asyncio.run(go())

    def markers(self) -> list[dict[str, Any]]:
        return [s.kwargs for s in self.client.spans if s.kwargs.get("name") == "handover"]

    def reasons(self) -> list[str]:
        return [m["metadata"]["reason"] for m in self.markers()]


def inference_llm() -> Any:
    return openai.LLM(model="m", api_key="k", base_url="http://localhost:9")  # never called


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("Ich habe starke Brustschmerzen.", "crisis"),
        ("Ich will nicht mehr leben.", "crisis"),
        ("Ich möchte mit einem Menschen sprechen.", "human_request"),
    ],
)
def test_handover_is_marked_on_the_trace_without_caller_content(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch, line: str, reason: str
) -> None:
    call = HandoverCall(conn, FakeClient(), monkeypatch)
    call.run("Guten Tag.", line, "Danke.")  # later turns add no second marker
    (marker,) = call.markers()
    assert marker["metadata"] == {"reason": reason}  # nothing else, even with capture on
    assert set(marker) == {"name", "as_type", "metadata"}
    assert all(s.ended for s in call.client.spans)


def test_two_empty_transcripts_are_marked_once(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = HandoverCall(conn, FakeClient(), monkeypatch)

    async def go() -> None:
        async with inference_llm() as model, AgentSession[None](llm=model) as session:
            attach_handover_report(session, call.agent)
            await session.start(call.agent)
            first = call.agent.on_unrecognized_speech()
            await first
            assert call.reasons() == []
            await call.agent.on_unrecognized_speech()
            await session.run(user_input="Ja.")

    asyncio.run(go())
    assert call.reasons() == ["handover_strikes"]


def test_two_low_confidence_turns_are_marked(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = HandoverCall(conn, FakeClient(), monkeypatch)
    ctx = call.agent.chat_ctx.copy()
    for text in ("krr mbl", "hmpf grl"):
        ctx.add_message(role="user", content=text).transcript_confidence = 0.1
    asyncio.run(call.agent.update_chat_ctx(ctx))
    call.agent.report_handovers()
    call.agent.report_handovers()
    assert call.reasons() == ["handover_strikes"]


def test_a_discarded_preemptive_run_leaves_no_marker(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = HandoverCall(conn, FakeClient(), monkeypatch)
    ctx = call.agent.chat_ctx.copy()
    ctx.add_message(role="user", content="Ich will nicht mehr leben.")  # never committed

    async def go() -> None:
        _ = [c async for c in call.agent.llm_node(ctx, [], ModelSettings())]

    asyncio.run(go())
    call.agent.report_handovers()
    assert call.markers() == []


def test_a_failing_tracer_leaves_the_handover_message_alone(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient()
    call = HandoverCall(conn, client, monkeypatch)

    def boom(**_: Any) -> Any:
        raise RuntimeError("down")

    client.spans[0].start_observation = boom  # type: ignore[method-assign]
    replies = call.run("Ich habe starke Brustschmerzen.")
    assert replies == [FIXED_MESSAGES[("emergency", "de")]]
    assert call.tracer.enabled is False


# --- how the call ended ----------------------------------------------------------------


class TracedCall:
    """A real text-mode AgentSession wired by ``attach_tracing``, as in the entrypoint; the
    tools are called directly, Langfuse is a fake and the LLM is never called."""

    def __init__(self, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch, **env: str):
        async def node(*_: Any) -> Any:
            yield "Gern."

        monkeypatch.setattr(Agent.default, "llm_node", node)
        self.client = FakeClient()
        monkeypatch.setattr(attach_mod, "get_client", lambda: self.client)
        self.settings = settings(TRACING_ENABLED="true", TRACING_CAPTURE_CONTENT="true", **env)
        self.service = ToolService(conn, lambda: NOW)

    def run(
        self,
        *lines: str,
        tools: Callable[[ToolService], None] = lambda service: None,
        events: tuple[tuple[Literal["close", "error"], Any], ...] = (),
        start: bool = True,
    ) -> None:
        callbacks: list[Any] = []
        ctx = SimpleNamespace(add_shutdown_callback=callbacks.append, job=None)

        async def go() -> None:
            async with inference_llm() as model, AgentSession[None](llm=model) as session:
                tracer = attach_tracing(
                    session, ctx, self.settings, achieved=lambda: self.service.achieved
                )
                assert tracer is not None
                attach_failure_guard(ctx, session, tracer)  # after tracing, as in main
                agent = Receptionist(self.service, on_handover=tracer.handover)
                attach_handover_report(session, agent)
                if start:
                    await session.start(agent)
                    for line in lines:
                        await session.run(user_input=line)
                    tools(self.service)
                    for name, event in events:
                        session.emit(name, event)
            for callback in callbacks:  # LiveKit runs these after the session is closed
                await callback()

        asyncio.run(go())

    def outcome(self) -> str:
        """The single outcome span's only field."""
        (span,) = [s for s in self.client.spans if s.kwargs.get("name") == "outcome"]
        assert set(span.kwargs) == {"name", "as_type", "metadata"}  # no text, ever
        assert set(span.kwargs["metadata"]) == {"outcome"}
        assert span.ended and span is self.client.spans[-1]  # its own span, at the end
        return str(span.kwargs["metadata"]["outcome"])


def offered_slot(service: ToolService) -> int:
    found = service.find_slots("so bald wie möglich", "any", None)
    return int(found.split("slot_id=")[1].split(":")[0])


def book(service: ToolService) -> int:
    result = service.book(offered_slot(service), NAME, "1980-03-12")
    return int(result.split("booking_id=")[1].split(",")[0])


def message(service: ToolService) -> None:
    service.take_message(NAME, "030 23125 456", "callback")


def book_and_message(service: ToolService) -> None:
    message(service)
    book(service)


def book_and_cancel(service: ToolService) -> None:
    service.cancel(book(service))


def cancel_and_message(service: ToolService) -> None:
    book_and_cancel(service)
    message(service)


def cancel_and_rebook(service: ToolService) -> None:
    book_and_cancel(service)
    book(service)


def failed_book(service: ToolService) -> None:
    with pytest.raises(SlotNotOffered):
        service.book(999_999, NAME, "1980-03-12")


@pytest.mark.parametrize(
    ("tools", "outcome"),
    [
        (book, "booked"),
        (book_and_message, "booked"),
        (message, "message_taken"),
        (lambda s: s.practice_info("parking", "de"), "info_given"),
        (book_and_cancel, "cancelled"),  # nothing left booked
        (cancel_and_message, "cancelled"),
        (cancel_and_rebook, "booked"),
        (lambda s: s.practice_info("other", "de"), "abandoned"),  # "I don't know"
        (offered_slot, "abandoned"),  # heard the slots, hung up
        (failed_book, "abandoned"),
        (lambda s: None, "abandoned"),
    ],
)
def test_outcome_follows_what_the_tools_did(
    conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    tools: Callable[[ToolService], None],
    outcome: str,
) -> None:
    call = TracedCall(conn, monkeypatch)
    call.run(f"Hier ist {NAME}.", tools=tools)
    assert call.outcome() == outcome


def test_a_handover_outranks_the_message_taken_after_it(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = TracedCall(conn, monkeypatch)
    call.run("Ich möchte mit einem Menschen sprechen.", tools=message)
    assert call.outcome() == "handover"


def test_a_session_closed_by_an_error_is_an_error(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = TracedCall(conn, monkeypatch)
    closed = CloseEvent(reason=CloseReason.ERROR)
    call.run(tools=message, events=(("close", closed),))
    assert call.outcome() == "error"


def test_a_session_that_never_started_is_an_error(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = TracedCall(conn, monkeypatch)
    call.run(start=False)
    assert call.outcome() == "error"


@pytest.mark.parametrize("demo_mode", ["true", "false"])
@pytest.mark.parametrize("kind", ["tts_error", "llm_error", "stt_error"])
def test_a_dead_provider_still_ends_the_call_in_error(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch, demo_mode: str, kind: str
) -> None:
    """agent/failure.py marks the error recoverable and hangs up itself, so the session
    never closes with ERROR; the outcome must say "error" all the same."""
    env = {"DEMO_MODE": demo_mode, "DEMO_HASH_KEY": "test-key-0123456789abcdef"}
    call = TracedCall(conn, monkeypatch, **env)
    error = SimpleNamespace(error=SimpleNamespace(type=kind, recoverable=False))
    call.run(events=(("error", error),))
    assert call.outcome() == "error"


# --- speech costs (bug: only LLM spans had a cost) --------------------------------------


def stt_metrics(audio_s: float) -> STTMetrics:
    return STTMetrics(
        label="stt",
        request_id="r",
        timestamp=0.0,
        duration=0.0,
        audio_duration=audio_s,
        streamed=True,
        metadata=Metadata(model_name="nova-3", model_provider="Deepgram"),
    )


def tts_metrics(characters: int) -> TTSMetrics:
    return TTSMetrics(
        label="tts",
        request_id="r",
        timestamp=0.0,
        ttfb=0.2,
        duration=0.9,
        audio_duration=3.0,
        cancelled=False,
        characters_count=characters,
        streamed=True,
        metadata=Metadata(model_name="eleven_flash_v2_5", model_provider="ElevenLabs"),
    )


def spans_named(client: FakeClient, name: str) -> list[FakeSpan]:
    return [s for s in client.spans if s.kwargs.get("name") == name]


@pytest.fixture
def rates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speech_rates, "DEEPGRAM_USD_PER_MINUTE", 0.006)
    monkeypatch.setattr(speech_rates, "DEEPGRAM_MULTI_USD_PER_MINUTE", 0.012)
    monkeypatch.setattr(speech_rates, "ELEVENLABS_USD_PER_CHARACTER", 0.0001)


def test_bug_no_speech_cost_stt_span_is_charged_for_the_audio_sent(rates: None) -> None:
    client = FakeClient()
    tracer, _, _ = make(client)
    tracer.stt_usage(stt_metrics(5.0))
    tracer.stt_usage(stt_metrics(5.0))
    tracer.caller_turn("Hallo", {"started_speaking_at": 1.0, "stopped_speaking_at": 2.0})
    tracer.caller_turn("Ja", {})  # no new audio since: nothing to charge twice
    first, second = spans_named(client, "stt")
    assert first.kwargs["as_type"] == "generation"  # Langfuse keeps cost on generations only
    assert first.kwargs["model"] == "nova-3"
    assert first.kwargs["usage_details"] == {"audio_ms": 10_000}
    assert first.kwargs["cost_details"] == pytest.approx({"input": 0.001, "total": 0.001})
    assert second.kwargs["cost_details"] is None


def test_bug_no_speech_cost_audio_after_the_last_turn_is_charged_once(rates: None) -> None:
    client = FakeClient()
    tracer, _, _ = make(client)
    tracer.stt_usage(stt_metrics(30.0))
    tracer.record_outcome(frozenset)
    tracer.finish()
    (rest,) = spans_named(client, "stt")
    assert rest.kwargs["cost_details"]["total"] == pytest.approx(0.003)
    assert rest.ended


def test_bug_no_speech_cost_multilingual_stt_has_its_own_rate(rates: None) -> None:
    client = FakeClient()
    tracer, _, _ = make(client, stt_language="multi")
    tracer.stt_usage(stt_metrics(60.0))
    tracer.finish()
    (span,) = spans_named(client, "stt")
    assert span.kwargs["cost_details"]["total"] == pytest.approx(0.012)


def test_bug_no_speech_cost_tts_span_is_charged_per_character(rates: None) -> None:
    client = FakeClient()
    tracer, _, _ = make(client, capture=True)
    tracer.tts_call(tts_metrics(120))
    (span,) = spans_named(client, "tts")
    assert span.kwargs["as_type"] == "generation" and span.ended
    assert span.kwargs["model"] == "eleven_flash_v2_5"
    assert span.kwargs["usage_details"] == {"characters": 120}
    assert span.kwargs["cost_details"] == pytest.approx({"input": 0.012, "total": 0.012})
    assert span.kwargs["metadata"]["latency_ms"] == 900.0
    assert span.kwargs.get("input") is None and span.kwargs.get("output") is None


def test_an_unset_speech_rate_records_no_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speech_rates, "DEEPGRAM_USD_PER_MINUTE", None)
    monkeypatch.setattr(speech_rates, "ELEVENLABS_USD_PER_CHARACTER", None)
    client = FakeClient()
    tracer, _, _ = make(client)
    tracer.stt_usage(stt_metrics(10.0))
    tracer.tts_call(tts_metrics(50))
    tracer.finish()
    for span in spans_named(client, "stt") + spans_named(client, "tts"):
        assert span.kwargs["cost_details"] is None
        assert span.kwargs["usage_details"]  # the quantity is still recorded
    assert tracer.enabled


def test_bug_no_speech_cost_session_stt_and_tts_metrics_reach_the_trace(
    monkeypatch: pytest.MonkeyPatch, rates: None
) -> None:
    client = FakeClient()
    monkeypatch.setattr(attach_mod, "get_client", lambda: client)
    stt, tts = rtc.EventEmitter[str](), rtc.EventEmitter[str]()
    session = SimpleNamespace(llm=None, stt=stt, tts=tts, on=lambda name: lambda fn: fn)
    ctx = SimpleNamespace(add_shutdown_callback=lambda cb: None, job=None)
    tracer = attach_tracing(session, ctx, settings(TRACING_ENABLED="true"))
    assert tracer is not None
    tts.emit("metrics_collected", tts_metrics(10))
    stt.emit("metrics_collected", stt_metrics(6.0))
    tracer.finish()
    assert spans_named(client, "tts")[0].kwargs["cost_details"]["total"] == pytest.approx(0.001)
    assert spans_named(client, "stt")[0].kwargs["cost_details"]["total"] == pytest.approx(0.0006)
