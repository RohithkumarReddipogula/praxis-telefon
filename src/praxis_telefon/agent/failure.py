"""When STT, LLM or TTS fails for good: play a recorded apology, then hang up.

Bug (2026-12-26, DISASTER_RECOVERY.md): the caller got silence, and LiveKit closed the
session without hanging up. "For good" means the first error that is left after LiveKit's
own retries (user decision 2026-12-26). The apology is a recording, so it needs no provider.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from livekit import rtc
from livekit.agents.voice.events import CloseReason

logger = logging.getLogger("praxis_telefon.turns")

# Raw 16-bit mono PCM, no decoder: LiveKit's audio_frames_from_file dropped the last 85 ms.
APOLOGY_PATH = Path(__file__).parent / "audio" / "apology.pcm"
APOLOGY_RATE = 24000
APOLOGY_TEXT = (
    "Entschuldigung, es gibt gerade eine technische Störung. Bitte rufen Sie später noch "
    "einmal an. Im Notfall wählen Sie die 112. Sorry, we have a technical problem. Please "
    "call again later. In an emergency, dial 112."
)
PARTICIPANT_TIMEOUT_S = 5.0
PLAYOUT_TIMEOUT_S = 30.0  # hang up even if the playback never finishes


class CallFailure:
    """One per call. ``fired`` is set as soon as the failure is seen."""

    def __init__(self, ctx: Any, session: Any, apology: Path) -> None:
        self._ctx = ctx
        self._session = session
        self._apology = apology
        self._callbacks: list[Callable[[], object]] = []
        self._task: asyncio.Task[None] | None = None
        self.fired = False

    def add_callback(self, callback: Callable[[], object]) -> None:
        """Run ``callback`` when the call fails; at once if it already has."""
        if self.fired:
            callback()
        else:
            self._callbacks.append(callback)

    async def wait(self) -> None:
        if self._task is not None:
            await self._task

    def on_error(self, ev: Any) -> None:
        error = ev.error
        if getattr(error, "recoverable", True):
            return  # LiveKit is still retrying
        # DO NOT REMOVE, and check it on every livekit-agents upgrade. This error is NOT
        # recoverable. We mark it so only to buy time for the apology: LiveKit emits this
        # event first and reads the flag afterwards (AgentActivity._on_error, then
        # AgentSession._on_error). If it stays False, the session may close before the
        # caller has heard anything. We hang up ourselves in _end_call. Later errors are
        # marked too (a dead STT stream is recreated and fails again and again).
        # tests/test_call_failure.py fails if an upgrade changes this.
        error.recoverable = True
        if self.fired:
            return
        self.fired = True
        kind = str(getattr(error, "type", "")).removesuffix("_error") or "provider"
        record = {"event": "call_failed", "component": kind}
        logger.error(json.dumps(record, separators=(",", ":")))
        for callback in self._callbacks:
            with contextlib.suppress(Exception):
                callback()
        self._task = asyncio.get_running_loop().create_task(self._end_call(f"{kind}_unavailable"))

    def on_close(self, ev: Any) -> None:
        """A session that closed on an error by another route: nothing can be said any
        more, but the line must not stay open."""
        if getattr(ev, "reason", None) == CloseReason.ERROR and not self.fired:
            self.fired = True
            self._task = asyncio.get_running_loop().create_task(hang_up(self._ctx))

    async def _end_call(self, reason: str) -> None:
        try:
            with contextlib.suppress(Exception):  # an STT can fail before the caller joins
                await asyncio.wait_for(self._ctx.wait_for_participant(), PARTICIPANT_TIMEOUT_S)
            try:
                await asyncio.wait_for(self._apologise(), PLAYOUT_TIMEOUT_S)
            except Exception as exc:
                logger.error("apology not played (%s)", type(exc).__name__)
            # After the audio: the web page disconnects as soon as it sees "busy".
            with contextlib.suppress(Exception):
                await self._ctx.room.local_participant.set_attributes(
                    {"demo_status": "busy", "demo_reason": reason}
                )
        finally:
            await hang_up(self._ctx)

    async def _apologise(self) -> None:
        if not self._apology.is_file():
            raise FileNotFoundError(self._apology)
        with contextlib.suppress(Exception):  # e.g. a greeting that nobody can answer
            await self._session.interrupt(force=True)
        await self._session.say(
            APOLOGY_TEXT,
            audio=_frames(self._apology.read_bytes()),
            allow_interruptions=False,
            add_to_chat_ctx=False,
        )


async def _frames(pcm: bytes) -> AsyncIterator[rtc.AudioFrame]:
    step = APOLOGY_RATE // 50 * 2  # 20 ms
    for start in range(0, len(pcm), step):
        chunk = pcm[start : start + step]
        yield rtc.AudioFrame(chunk.ljust(step, b"\0"), APOLOGY_RATE, 1, step // 2)


async def hang_up(ctx: Any) -> None:
    """Delete the room (ends a phone call); if that fails, at least leave the job."""
    try:
        await ctx.delete_room()
    except Exception as exc:
        logger.error("could not delete the room (%s)", type(exc).__name__)
        with contextlib.suppress(Exception):
            ctx.shutdown(reason="call failed")


def guard_call(ctx: Any, session: Any, *, apology: Path = APOLOGY_PATH) -> CallFailure:
    """Attach before ``session.start``: a provider can fail while the session starts."""
    failure = CallFailure(ctx, session, apology)
    session.on("error", failure.on_error)
    session.on("close", failure.on_close)
    return failure
