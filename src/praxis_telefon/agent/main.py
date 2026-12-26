"""LiveKit entrypoint for the Praxis-Telefon voice agent.

Run with ``uv run python -m praxis_telefon.agent.main console`` (see README).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from livekit.agents import (
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    FunctionToolsExecutedEvent,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.agents.llm import ChatMessage
from livekit.agents.voice.turn import EndpointingOptions, InterruptionOptions
from livekit.plugins import deepgram, elevenlabs, openai, silero
from livekit.plugins.openai.models import OpenRouterProviderPreferences
from openai import AsyncClient

from praxis_telefon.agent import demo
from praxis_telefon.agent.barge_in import attach_barge_in
from praxis_telefon.agent.claim_check import ClaimTracker
from praxis_telefon.agent.console_audio import release_console_audio
from praxis_telefon.agent.failure import CallFailure, guard_call, hang_up
from praxis_telefon.agent.late_transcript import attach_late_transcript
from praxis_telefon.agent.prompts import GREETING_DE
from praxis_telefon.agent.receptionist import Receptionist
from praxis_telefon.agent.tool_filler import is_tool_filler
from praxis_telefon.agent.tool_service import ToolService
from praxis_telefon.agent.turn_log import build_turn_record, format_turn_record
from praxis_telefon.agent.unrecognized_speech import attach_unrecognized_speech
from praxis_telefon.config import Settings
from praxis_telefon.db.schema import PRACTICE_TZ, connect
from praxis_telefon.db.seed import seed
from praxis_telefon.logging_privacy import install_pii_filter
from praxis_telefon.safety.phrases import Language
from praxis_telefon.tracing import attach_tracing

logger = logging.getLogger("praxis_telefon.turns")

OPENROUTER_URL = "https://openrouter.ai/api/v1"
APP_NAME = "Praxis-Telefon"
ELEVENLABS_MODEL = "eleven_flash_v2_5"
DEEPGRAM_MODEL = "nova-3"

# Phone tuning: answer within ~1.5 s even if the turn detector is unsure.
# Trade-off: long mid-sentence pauses (dates of birth, insurance numbers) may get cut off.
ENDPOINTING: EndpointingOptions = {"min_delay": 0.4, "max_delay": 1.5}

# "vad": barge-in is decided locally by Silero. The default "adaptive" detector in
# console/dev mode streams caller audio to agent-gateway.livekit.cloud.
# false_interruption_timeout 1.0 (default 2.0): "mhm" or a cough paused the agent for
# about 2 s before it resumed (voice test 2026-11-07). Risk: a late transcript after the
# resume cuts the agent again (barge_in outcome resumed_then_stopped). min_duration stays
# at LiveKit's 0.5 s.
INTERRUPTION: InterruptionOptions = {"mode": "vad", "false_interruption_timeout": 1.0}

server = AgentServer()


def practice_now() -> datetime:
    return datetime.now(PRACTICE_TZ)


class DatabaseMissing(RuntimeError):
    pass


def ensure_database(settings: Settings) -> None:
    """The synthetic database exists; with SEED_ON_START (the cloud container) it is
    created from the seed (28 days from today, synthetic only). An existing one is kept."""
    path = settings.database_path
    if path.exists():
        return
    if not settings.seed_on_start:
        raise DatabaseMissing(
            f"Database {path} not found. Create it with: uv run python -m praxis_telefon.db.seed"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        seed(conn, start=datetime.now(PRACTICE_TZ).date())
    finally:
        conn.close()


def open_database(settings: Settings) -> ToolService:
    ensure_database(settings)
    return ToolService(connect(settings.database_path), practice_now)


def stt_options(settings: Settings) -> dict[str, Any]:
    """Deepgram options. The call's language unless STT_LANGUAGE says otherwise.

    `multi` beat `de` on synthetic German (docs/experiments/stt-language.md) but in M1
    heard real non-native German as English and on 2026-11-07 tagged it Telugu, so it
    stays opt-in; STT_LANGUAGE_HINT (multi only) biases it toward de/en.
    """
    opts: dict[str, Any] = {
        "model": DEEPGRAM_MODEL,
        "language": settings.stt_language or settings.default_language,
    }
    if settings.stt_language_hint:
        opts["language_hint"] = list(settings.stt_language_hint)
    return opts


def stt_switcher(settings: Settings, session: Any) -> Callable[[Language], None] | None:
    """Option B (docs/experiments/stt-language.md): the Deepgram stream follows the call
    language (de, en on an explicit request). Off when STT_LANGUAGE fixes the language."""
    if settings.stt_language:
        return None

    def switch(language: Language) -> None:
        if session.stt is not None:
            session.stt.update_options(language=language)  # reconnects the stream

    return switch


def openrouter_provider() -> OpenRouterProviderPreferences:
    # Fastest provider first; skip providers that store or train on prompts.
    return {"sort": "latency", "data_collection": "deny"}


def openrouter_body(session_id: str) -> dict[str, Any]:
    """OpenRouter fields beyond the OpenAI API, sent with every request of the call."""
    return {
        "provider": openrouter_provider(),
        # Automatic prompt caching (Anthropic): the cache breakpoint sits at the end of
        # each request, so a turn reads all the previous turn sent (tools, system
        # prompt, history) at 0.1x the input price; 5 minutes TTL, writes 1.25x.
        "cache_control": {"type": "ephemeral"},
        # Sticky routing from the first request on: later turns of the call go to the
        # provider that holds the cache. Random per call, no caller data.
        "session_id": session_id,
    }


def build_llm(
    settings: Settings, *, session_id: str | None = None, client: AsyncClient | None = None
) -> openai.LLM:
    """The LLM for one call, via OpenRouter. ``client`` is for tests only."""
    return openai.LLM(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=OPENROUTER_URL,
        client=client,
        reasoning_effort=settings.llm_reasoning_effort,
        extra_body=openrouter_body(session_id or uuid.uuid4().hex),
        extra_headers={"X-Title": APP_NAME},
    )


def turn_handling_options() -> TurnHandlingOptions:
    return TurnHandlingOptions(
        # v1-mini runs locally (supports German); "v1" would use LiveKit Cloud Inference.
        turn_detection=inference.TurnDetector(version="v1-mini"),
        endpointing=ENDPOINTING,
        interruption=INTERRUPTION,
    )


def build_session(settings: Settings) -> AgentSession[Any]:
    return AgentSession(
        stt=deepgram.STT(**stt_options(settings), api_key=settings.deepgram_api_key),
        llm=build_llm(settings),
        tts=elevenlabs.TTS(
            voice_id=settings.elevenlabs_voice_id,
            model=ELEVENLABS_MODEL,
            api_key=settings.elevenlabs_api_key,
        ),
        vad=silero.VAD.load(),
        turn_handling=turn_handling_options(),
    )


def attach_turn_logger(session: AgentSession[Any]) -> None:
    # last_user: the caller's STT/EOU metrics, for the first record after the line only.
    # caller_stopped_at: kept for every record until the next line (filler, then answer).
    state: dict[str, Any] = {"turn": 0, "last_user": None, "caller_stopped_at": None}

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        if not isinstance(item, ChatMessage):
            return
        if item.role == "user":
            state["last_user"] = dict(item.metrics)
            stopped = item.metrics.get("stopped_speaking_at")
            state["caller_stopped_at"] = stopped if isinstance(stopped, int | float) else None
        elif item.role == "assistant":
            state["turn"] += 1
            record = build_turn_record(
                state["turn"],
                state["last_user"],
                dict(item.metrics),
                interrupted=item.interrupted,
                is_filler=is_tool_filler(item.text_content or ""),
                caller_stopped_at=state["caller_stopped_at"],
            )
            state["last_user"] = None
            logger.info(format_turn_record(record))


def attach_claim_check(session: AgentSession[Any]) -> None:
    """Log when the agent says a booking changed before the matching tool succeeded."""
    tracker = ClaimTracker()

    @session.on("function_tools_executed")
    def _on_tools(ev: FunctionToolsExecutedEvent) -> None:
        for output in ev.function_call_outputs:
            tracker.tool_result(output.name, ok=not output.is_error)

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        if not isinstance(item, ChatMessage) or item.role != "assistant":
            return
        for action in tracker.unbacked(item.text_content or ""):
            # Action name only, never the spoken text.
            record = {"event": "unbacked_claim", "action": action}
            logger.warning(json.dumps(record, separators=(",", ":")))


def attach_failure_guard(ctx: Any, session: Any, tracer: Any = None) -> CallFailure:
    """STT, LLM or TTS dead for good: recorded apology, hang up (agent/failure.py). The
    session does not close with ERROR then, so the trace is told here."""
    failure = guard_call(ctx, session)
    if tracer is not None:
        failure.add_callback(tracer.call_failed)
    return failure


def attach_handover_report(session: AgentSession[Any], agent: Receptionist) -> None:
    """Report a handover once the caller's turn that caused it is in the conversation."""

    @session.on("conversation_item_added")
    def _on_item(ev: ConversationItemAddedEvent) -> None:
        if isinstance(ev.item, ChatMessage) and ev.item.role == "user":
            agent.report_handovers()


@server.rtc_session(agent_name="praxis-telefon")
async def entrypoint(ctx: JobContext) -> None:
    # Runs in the job process after LiveKit configured logging there.
    install_pii_filter()
    settings = Settings.from_env()
    logger.setLevel(settings.log_level)

    service = open_database(settings)
    session = build_session(settings)
    attach_turn_logger(session)
    attach_claim_check(session)
    # no-op unless TRACING_ENABLED; never raises
    tracer = attach_tracing(session, ctx, settings, achieved=lambda: service.achieved)
    ctx.add_shutdown_callback(service.close)
    # Console mode: stop mic/speaker before the job loop closes (Ctrl+C traceback).
    ctx.add_shutdown_callback(release_console_audio)

    # record=False: do not upload call audio/transcripts to LiveKit Cloud observability.
    agent = Receptionist(
        service,
        on_language_change=stt_switcher(settings, session),
        on_handover=tracer.handover if tracer else None,
    )
    attach_handover_report(session, agent)
    # Caller spoke but STT produced nothing: counts as a strike (two in a row: handover).
    attach_unrecognized_speech(session, agent.on_unrecognized_speech)
    # Part C measurements: time to quiet on barge-in; finals after the turn was committed.
    attach_barge_in(session)
    attach_late_transcript(session)
    # STT, LLM or TTS dead for good: recorded apology, hang up. Before start: it can fail there.
    failure = attach_failure_guard(ctx, session, tracer)

    await session.start(agent=agent, room=ctx.room, record=False)
    if settings.demo_mode:
        await run_demo_call(ctx, session, settings, failure)
    elif not failure.fired:
        session.say(GREETING_DE, allow_interruptions=False)


async def run_demo_call(
    ctx: JobContext, session: AgentSession[Any], settings: Settings, failure: CallFailure
) -> None:
    """Public demo (agent/demo.py): limits per channel (phone: per caller and day; browser:
    minutes per day and month), the demo greeting, and the call ended after its maximum. A
    refused call gets the busy signal for the web page, a fixed message and a hang-up (no
    LLM). A dead provider ends the call through ``failure`` (agent/failure.py)."""
    try:
        participant = await ctx.wait_for_participant()
    except RuntimeError:  # "room disconnected while waiting for participant": a visitor who
        # left (closed the tab, console reconnect) before joining; no call, no minutes
        logger.info(json.dumps({"event": "demo_no_participant"}, separators=(",", ":")))
        return
    channel = demo.channel_of(participant.attributes)
    caller = (
        None
        if channel == "web"
        else demo.caller_hash(participant.attributes.get("sip.phoneNumber"), settings.demo_hash_key)
    )
    limiter = demo.CallLimiter(settings.demo_usage_db, settings.demo_limits)
    decision = limiter.start(caller, practice_now(), channel)
    record = {
        "event": "demo_call",
        "channel": channel,
        "caller": caller or "withheld",
        "allowed": decision.allowed,
        "reason": decision.reason,
        "max_s": decision.max_s,
    }
    logger.info(json.dumps(record, separators=(",", ":")))  # keyed hash only, never the number
    if not decision.allowed:
        await demo.tell_busy(ctx, session, decision.reason, failure)
        return

    started = asyncio.get_running_loop().time()

    async def end_after_limit() -> None:
        warn, end = demo.call_schedule(decision.max_s, settings.demo_limits.warn_before_s)
        if warn is not None:
            await asyncio.sleep(warn)
            with contextlib.suppress(Exception):
                session.say(demo.MESSAGES["warn"], allow_interruptions=False)
        await asyncio.sleep(end - (warn or 0))
        with contextlib.suppress(Exception):
            await session.say(demo.MESSAGES["end"], allow_interruptions=False)
        await hang_up(ctx)  # hangs up the phone call, whatever could be said

    timer = asyncio.create_task(end_after_limit())
    failure.add_callback(timer.cancel)  # no time warning over the apology

    async def on_end() -> None:
        timer.cancel()
        limiter.end(decision, asyncio.get_running_loop().time() - started)

    ctx.add_shutdown_callback(on_end)
    if not failure.fired:
        session.say(demo.DEMO_GREETING, allow_interruptions=False)


if __name__ == "__main__":
    # Only the running agent loads .env (job processes inherit the environment);
    # importing this module, e.g. in tests, never does.
    load_dotenv()
    cli.run_app(server)
