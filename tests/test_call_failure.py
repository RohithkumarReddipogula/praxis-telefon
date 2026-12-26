"""Bug (2026-12-26, DISASTER_RECOVERY.md): when STT, LLM or TTS failed for good, the caller
got silence, and LiveKit closed the session without hanging up.

These tests run a real AgentSession with failing fake providers, on purpose: the fix marks
LiveKit's error as recoverable to buy time for the apology, so an upgrade that changes how
LiveKit reads that flag must fail here.
"""

from __future__ import annotations

import asyncio
import io as io_module
import json
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    Agent,
    AgentSession,
    APIStatusError,
    llm,
    stt,
    tts,
)
from livekit.agents.voice import io
from livekit.agents.voice.events import CloseReason

from praxis_telefon.agent import demo, failure, main
from praxis_telefon.agent.console_audio import release_console_audio
from praxis_telefon.config import Settings
from tests.test_agent_options import ENV
from tests.test_demo_web import KEY

APOLOGY_S = 0.7


def _refused() -> APIStatusError:
    return APIStatusError("refused", status_code=401)


class FakeTTS(tts.TTS[Any]):
    def __init__(self, *, broken: bool) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=24000, num_channels=1
        )
        self.broken = broken

    def synthesize(self, text: str, *, conn_options: Any = DEFAULT_API_CONNECT_OPTIONS) -> Any:
        return FakeChunks(tts=self, input_text=text, conn_options=conn_options)


class FakeChunks(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        if self._tts.broken:  # type: ignore[attr-defined]
            raise _refused()
        output_emitter.initialize(
            request_id="x", sample_rate=24000, num_channels=1, mime_type="audio/pcm"
        )
        output_emitter.push(b"\0" * 4800)


class BrokenLLM(llm.LLM[Any]):
    def chat(self, *, chat_ctx: Any, tools: Any = None, **kwargs: Any) -> Any:
        return BrokenLLMStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=DEFAULT_API_CONNECT_OPTIONS
        )


class BrokenLLMStream(llm.LLMStream):
    async def _run(self) -> None:
        raise _refused()


class BrokenSTT(stt.STT[Any]):
    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=True))

    async def _recognize_impl(self, buffer: Any, **kwargs: Any) -> Any:
        raise _refused()

    def stream(self, *, conn_options: Any = DEFAULT_API_CONNECT_OPTIONS, **kwargs: Any) -> Any:
        return BrokenSTTStream(stt=self, conn_options=conn_options)


class BrokenSTTStream(stt.RecognizeStream):
    async def _run(self) -> None:
        raise _refused()


class Caller(io.AudioOutput):
    """Counts the audio the caller would get."""

    def __init__(self, log: list[str]) -> None:
        super().__init__(label="caller", capabilities=io.AudioOutputCapabilities(pause=False))
        self.seconds = 0.0
        self._segment = 0.0
        self._log = log

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._segment:
            self.on_playback_started(created_at=time.time())
        self._segment += frame.duration
        self.seconds += frame.duration

    def flush(self) -> None:
        super().flush()
        if self._segment:
            self._log.append("audio")
            self.on_playback_finished(playback_position=self._segment, interrupted=False)
            self._segment = 0.0

    def clear_buffer(self) -> None:
        self.flush()


class Job:
    """The JobContext calls the failure path makes."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.attributes: dict[str, str] = {}
        self.room = self
        self.local_participant = self
        self.hung_up = asyncio.Event()

    async def wait_for_participant(self) -> None:
        return None

    async def set_attributes(self, attributes: dict[str, str]) -> None:
        self.attributes.update(attributes)
        self.log.append("signal")

    async def delete_room(self) -> None:
        self.log.append("hang_up")
        self.hung_up.set()

    def shutdown(self, reason: str = "") -> None:
        self.log.append("shutdown")


@pytest.fixture
def apology(tmp_path: Path) -> Path:
    path = tmp_path / "apology.pcm"
    path.write_bytes(b"\0\0" * int(24000 * APOLOGY_S))
    return path


async def _call(broken: str, apology: Path) -> tuple[Job, Caller, list[str]]:
    job = Job()
    caller = Caller(job.log)
    session: AgentSession[None] = AgentSession(
        stt=BrokenSTT() if broken == "stt" else NOT_GIVEN,
        llm=BrokenLLM(),
        tts=FakeTTS(broken=broken == "tts"),
    )
    session.output.audio = caller
    closed: list[str] = []
    session.on("close", lambda ev: closed.append(ev.reason.value))
    failure.guard_call(job, session, apology=apology)
    await session.start(agent=Agent(instructions="x"), record=False)
    if broken == "tts":
        session.say("Guten Tag.")
    elif broken == "llm":
        session.generate_reply(user_input="Hallo?")
    await asyncio.wait_for(job.hung_up.wait(), 10)
    await asyncio.sleep(1.5)  # STT keeps failing and recreating; nothing may happen twice
    still_closed = list(closed)
    await session.aclose()
    return job, caller, still_closed


@pytest.mark.parametrize("broken", ["tts", "llm", "stt"])
def test_dead_provider_plays_the_apology_once_then_hangs_up(broken: str, apology: Path) -> None:
    job, caller, closed = asyncio.run(_call(broken, apology))
    assert caller.seconds == pytest.approx(APOLOGY_S, abs=0.05)
    assert job.log == ["audio", "signal", "hang_up"]  # signal after the audio: the page leaves
    assert job.attributes == {"demo_status": "busy", "demo_reason": f"{broken}_unavailable"}
    assert closed == []  # LiveKit did not close the session under the apology


# --- the apology cannot be played: hang up all the same ---------------------------------


class Session:
    """The session calls of the failure path and of main.py, with fakes."""

    def __init__(self, log: list[str], *, say: str = "ok") -> None:
        self.said: list[str] = []
        self.handlers: dict[str, list[Any]] = {}
        self.had_error_handler_at_start: bool | None = None
        self._log = log
        self._say = say  # ok | stalls | raises
        self.stt = None
        self.llm = None

    def on(self, name: str, fn: Any = None) -> Any:
        def register(handler: Any) -> Any:
            self.handlers.setdefault(name, []).append(handler)
            return handler

        return register if fn is None else register(fn)

    def emit(self, name: str, event: Any) -> None:
        for handler in self.handlers.get(name, []):
            handler(event)

    async def start(self, **_: Any) -> None:
        self.had_error_handler_at_start = bool(self.handlers.get("error"))

    async def interrupt(self, **_: Any) -> None:
        return None

    def say(self, text: str, **_: Any) -> Any:
        if self._say == "raises":
            raise RuntimeError("AgentSession isn't running")
        self.said.append(text)
        self._log.append("apology" if text == failure.APOLOGY_TEXT else "say")

        async def playout() -> None:
            if self._say == "stalls":
                await asyncio.sleep(60)

        return asyncio.ensure_future(playout())


def _final_error(kind: str = "tts_error") -> Any:
    return SimpleNamespace(error=SimpleNamespace(type=kind, recoverable=False))


@pytest.mark.parametrize("problem", ["stalls", "raises", "no_file"])
def test_the_hang_up_does_not_depend_on_the_apology(
    problem: str, apology: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(failure, "PLAYOUT_TIMEOUT_S", 0.1)

    async def scenario() -> Job:
        job = Job()
        session = Session(job.log, say="ok" if problem == "no_file" else problem)
        path = apology.with_name("missing.pcm") if problem == "no_file" else apology
        failure.guard_call(job, session, apology=path)
        session.emit("error", _final_error())
        await asyncio.wait_for(job.hung_up.wait(), 2)
        return job

    assert asyncio.run(scenario()).log[-1] == "hang_up"


def test_a_room_that_cannot_be_deleted_ends_the_job(apology: Path) -> None:
    class Stuck(Job):
        async def delete_room(self) -> None:
            raise RuntimeError("no server")

    async def scenario() -> Job:
        job = Stuck()
        session = Session(job.log)
        call = failure.guard_call(job, session, apology=apology)
        session.emit("error", _final_error())
        await call.wait()
        return job

    assert asyncio.run(scenario()).log[-1] == "shutdown"


# --- wired into both modes (step 2) -----------------------------------------------------


def _settings(tmp_path: Path, *, demo_mode: bool, **env: str) -> Settings:
    return Settings.from_env(
        {
            **ENV,
            "DEMO_MODE": "1" if demo_mode else "",
            "DEMO_HASH_KEY": KEY,
            "DEMO_USAGE_DB": str(tmp_path / "u.db"),
            "DATABASE_PATH": str(tmp_path / "praxis.db"),
            "SEED_ON_START": "1",
            **env,
        }
    )


class DemoJob(Job):
    async def wait_for_participant(self) -> Any:
        return SimpleNamespace(attributes={"channel": "web"})

    def add_shutdown_callback(self, fn: Any) -> None:
        self.__dict__.setdefault("callbacks", []).append(fn)


@pytest.mark.parametrize("demo_mode", [True, False])
def test_the_guard_is_attached_before_the_session_starts(
    demo_mode: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, demo_mode=demo_mode)
    job = DemoJob()
    session = Session(job.log)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls: settings))
    monkeypatch.setattr(main, "build_session", lambda _: session)
    monkeypatch.setattr(main, "install_pii_filter", lambda: None)

    async def scenario() -> None:
        await main.entrypoint(cast(Any, job))
        for fn in job.__dict__.get("callbacks", []):
            if fn is not release_console_audio:
                await fn()

    asyncio.run(scenario())
    assert session.had_error_handler_at_start is True


def _demo_call(
    tmp_path: Path, apology: Path, *, fail: str, say: str = "ok", **env: str
) -> tuple[DemoJob, Session]:
    """``fail``: "before" or "after" run_demo_call."""

    async def scenario() -> tuple[DemoJob, Session]:
        job = DemoJob()
        session = Session(job.log, say=say)
        call = failure.guard_call(job, session, apology=apology)
        if fail == "before":
            session.emit("error", _final_error("stt_error"))
        await main.run_demo_call(
            cast(Any, job), cast(Any, session), _settings(tmp_path, demo_mode=True, **env), call
        )
        if fail == "after":
            session.emit("error", _final_error())
        await asyncio.sleep(2.5)  # past the warning and the end of a 2 s call
        for fn in job.__dict__.get("callbacks", []):
            await fn()
        return job, session

    return asyncio.run(scenario())


def test_no_time_warning_talks_over_the_apology(tmp_path: Path, apology: Path) -> None:
    env = {"DEMO_MAX_CALL_S": "2", "DEMO_WARN_BEFORE_S": "1"}
    job, session = _demo_call(tmp_path, apology, fail="after", **env)
    assert session.said == [demo.DEMO_GREETING, failure.APOLOGY_TEXT]
    assert job.log.count("hang_up") == 1


def test_no_greeting_once_the_call_has_failed(tmp_path: Path, apology: Path) -> None:
    job, session = _demo_call(tmp_path, apology, fail="before")
    assert session.said == [failure.APOLOGY_TEXT] and job.log.count("hang_up") == 1


def test_a_refused_call_with_a_dead_voice_still_gets_the_apology(
    tmp_path: Path, apology: Path
) -> None:
    """tell_busy hangs up after its message; the failure path must finish first."""

    async def scenario() -> list[str]:
        job = DemoJob()

        class DeadVoice(Session):
            def say(self, text: str, **kwargs: Any) -> Any:
                if text != failure.APOLOGY_TEXT:
                    self.emit("error", _final_error())  # the busy message cannot be spoken
                return super().say(text, **kwargs)

        session = DeadVoice(job.log)
        call = failure.guard_call(job, session, apology=apology)
        await demo.tell_busy(job, session, "web_daily_minutes", call)
        await call.wait()
        return job.log

    log = asyncio.run(scenario())
    assert log.index("apology") < log.index("hang_up")


# --- the demo time limit hangs up even when nothing can be said (step 3) -----------------


def test_the_demo_time_limit_hangs_up_on_a_closed_session(tmp_path: Path, apology: Path) -> None:
    class Closed(Session):
        def say(self, text: str, **kwargs: Any) -> Any:
            if text in demo.MESSAGES.values():
                raise RuntimeError("AgentSession isn't running")
            return super().say(text, **kwargs)

    async def scenario() -> list[str]:
        job = DemoJob()
        session = Closed(job.log)
        call = failure.guard_call(job, session, apology=apology)
        env = {"DEMO_MAX_CALL_S": "2", "DEMO_WARN_BEFORE_S": "1"}
        await main.run_demo_call(
            cast(Any, job),
            cast(Any, session),
            _settings(tmp_path, demo_mode=True, **env),
            call,
        )
        await asyncio.wait_for(job.hung_up.wait(), 4)
        for fn in job.__dict__["callbacks"]:
            await fn()
        return job.log

    assert asyncio.run(scenario())[-1] == "hang_up"


# --- a session that closes on an error by another route (step 4) -------------------------


@pytest.mark.parametrize(("reason", "hangs_up"), [("error", True), ("user_initiated", False)])
def test_a_session_closed_on_an_error_does_not_leave_the_line_open(
    reason: str, hangs_up: bool, apology: Path
) -> None:
    async def scenario() -> list[str]:
        job = Job()
        session = Session(job.log)
        failure.guard_call(job, session, apology=apology)
        session.emit("close", SimpleNamespace(reason=CloseReason(reason)))
        await asyncio.sleep(0.05)
        return job.log

    assert asyncio.run(scenario()) == (["hang_up"] if hangs_up else [])


# --- the recording (step 6) -------------------------------------------------------------


def test_the_apology_recording_is_in_the_repo_and_in_the_image() -> None:
    """Fails until recorded: uv run python -m praxis_telefon.agent.record_apology"""
    path = failure.APOLOGY_PATH
    assert path.is_file(), "record it: uv run python -m praxis_telefon.agent.record_apology"
    seconds = path.stat().st_size / (2 * failure.APOLOGY_RATE)
    assert 8 < seconds < failure.PLAYOUT_TIMEOUT_S - 5  # both languages, and it can finish
    ignored = Path(".dockerignore").read_text().split()
    assert not any(path.match(pattern) for pattern in ignored if not pattern.startswith("#"))


def test_the_recording_script_asks_for_raw_audio_in_the_agents_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from praxis_telefon.agent import record_apology

    seen: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> Any:
        seen.update(url=request.full_url, body=json.loads(request.data), key=request.headers)
        return io_module.BytesIO(b"\1\0" * 100)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = tmp_path / "apology.pcm"
    record_apology.record({"ELEVENLABS_API_KEY": "k", "ELEVENLABS_VOICE_ID": "v1"}, out)
    assert out.read_bytes() == b"\1\0" * 100
    assert seen["url"].endswith("/v1/text-to-speech/v1?output_format=pcm_24000")
    assert seen["body"] == {"text": failure.APOLOGY_TEXT, "model_id": main.ELEVENLABS_MODEL}
    assert seen["key"]["Xi-api-key"] == "k"
