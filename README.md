# Praxis-Telefon

A German-first, English-capable AI phone receptionist for a doctor's practice: it books, moves and cancels appointments, answers practice questions and takes messages, on a real phone line and in the browser.

## Try it

- **Call this number to talk to the agent:** +1 484 998 6615
- **Live web demo (in the browser, no phone needed):** https://praxis-telefon-production.up.railway.app

This is a demo of a fictional practice (Hausarztpraxis Dr. Weber) with synthetic data. Please do not give real personal or health data; make up a name and a date of birth. Calls are limited to 5 minutes, and the number of demo calls per day and month is limited.

## What it does

- **Appointments:** finds up to three free slots from the caller's own words ("next Tuesday", "Ende der Woche", "tomorrow afternoon") and books, moves or cancels after reading the details back and getting a clear yes. Code turns the words into dates in Europe/Berlin; the LLM never computes a date.
- **Practice questions:** opening hours, address, parking, repeat prescriptions, referrals, sick notes, holidays, insurance card, new patients, answered only from a synthetic FAQ. Anything else: "I don't know, shall I take a message?".
- **Messages for the team:** name, callback number and a fixed category, no medical details.
- **German and English:** German by default. "English" or "Können wir Englisch sprechen?" switches the call, "Deutsch, bitte" switches back.
- **Safety:** emergency and suicide phrases get a fixed, uninterruptible message without the LLM; a request for a human, or two unrecognised turns in a row, hands over to message-only mode.

## Key numbers

| Measure | Result | Source |
|---|---|---|
| Offline tests (Python) | 2,698, no keys or network needed | `uv run pytest` |
| Web tests (Node 24) | 69 | `cd web && npm test` |
| Live LLM tests | 135 of 135 passed, about $0.11 per run | `tests/live/`, run of 2026-12-26 |
| Scenario evaluation | 240 of 240 passed (100 %, 95 % interval 98.4 to 100 %), 48 scenarios x 5, $0.219 | `eval/harness`, run of 2026-12-26 |
| Baseline (before the privacy fixes) | 200 of 200, 40 scenarios x 5, $0.135 | same harness |
| Unbacked claims, invented facts, wrong language | 0 of 240 each | same run |
| Caller line to first speech | p50 1.03 s, p95 2.52 s | scenario run, text mode (LLM and tools, no STT or TTS) |
| Caller line to the answer | p50 1.75 s, p95 3.57 s | same |
| Barge-in: time until the agent is quiet | 0.40 s and 0.50 s | voice test, real interruptions |
| Prompt cache | 78 % of prompt tokens read from the cache; when it was introduced, the cost of a live run fell from $0.14 to $0.055 | live run of 2026-12-26; cost comparison from M3 |

Latency in text mode excludes speech recognition and synthesis. In real calls Deepgram's final transcript arrives about 0.13 s after the caller stops (synthetic A/B) and ElevenLabs delivers first audio in about 0.16 s (a single console measurement). Samples are small: five runs per scenario, one non-native speaker for the voice tests.

### How we got here

Single console calls in the first milestone (MacBook microphone, German), measured from the caller stopping to the agent's first audio. One call per row, so read it as the story of the decisions, not as a benchmark:

| LLM (via OpenRouter) | Reasoning | Max endpointing | LLM time to first token | End to end |
|---|---|---|---|---|
| Gemini 3.8 Flash | medium (default) | 3.0 s (default) | 6.8 s | 9.5 s |
| Gemini 3.8 Flash | low | 1.5 s | 2.96 s | 3.7 s |
| Claude Haiku 5.5 | none | 1.5 s | 0.79 s | 1.6 s |

Haiku with reasoning `none` was fast but sometimes spoke its reasoning before tools. The next milestone moved to reasoning `low` (0 leaks, +58 ms LLM time to first token) and added the code-spoken "Einen Moment, bitte." filler, which brought first speech before tools back from 2.1 s to 1.2 s (p50, text mode; see the reasoning-leak experiment below).

## How it works

```
caller (phone or browser)
   |  WebRTC / SIP
LiveKit Cloud  ---  agent worker (Python, LiveKit Agents, eu-central)
                       Deepgram Nova-3 (speech to text)
                       Claude Haiku 5.5 via OpenRouter (one tool-calling LLM, reasoning "low", prompt caching)
                       ElevenLabs Flash v2.5 (text to speech)
                       SQLite (appointments, synthetic seed data)
browser: small page + token endpoint (Node, Railway, Amsterdam), Cloudflare Turnstile
```

- The agent runs on LiveKit Cloud (project in the EU data region, agent in Frankfurt). The web page and its token endpoint run on Railway in Amsterdam.
- The LLM only chooses what to say and which tool to call. Code owns state, dates, safety decisions, consent and every write to the database.
- Interruption detection (Silero) runs locally in the agent, not in the cloud.

## Safety and privacy

- **Consent before changes:** `book`, `move_booking` and `cancel_booking` run only after a read-back and a clear yes from the caller, checked in code (`agent/consent.py`). A refusal blocks the action; the agent never tells the caller which word to say.
- **No third-party data:** a booking lookup works only for a name the caller introduced as their own, and the sentence filter blocks asking for another person's date of birth. Other people's appointments go to a message for the team. Limit: name plus date of birth is the only check, so a caller who claims to be the patient gets through.
- **Honest speech:** every sentence passes filters before it is spoken. Claims such as "booked" need the matching tool result, spoken reasoning and invented weekdays or practice facts are blocked, and the language filter follows the call's language. At most one retry per reply, then a fixed sentence.
- **Logs:** labels, times and counts only, never transcripts or audio. Phone numbers are stored only as a keyed hash (HMAC-SHA256); on the web page the visitor's IP address is stored only as a keyed hash, erased after the day.
- **Demo limits:** phone calls last at most 5 minutes (warning at 4), 3 calls per caller and day, 15 calls and 45 minutes per day. Web calls: 5 minutes each, 20 minutes a day (at most 4 calls), 60 minutes a month, 3 per visitor and day, Cloudflare Turnstile before a token is issued. When a limit is reached, or the voice fails, the agent signals "busy" to the page and hangs up, never fails silently.
- **Honest wording on the page:** the privacy notice names every service that receives the caller's voice (Deepgram, OpenRouter with Claude, ElevenLabs, LiveKit, Cloudflare Turnstile) and says that Railway's technical logs may be stored outside the EU.

## Engineering highlights

- **Evaluation harness** (`eval/harness/`, `eval/scenarios/`): 48 scripted YAML scenarios with rule-based callers, run in text mode, N = 5, four worker processes and a hard cost cap. Checks come from the database and the transcript: task success, right tools, unbacked claims, forbidden phrases, language per turn, read-back equals saved value. Wilson intervals per scenario, bootstrap intervals overall, and a paired `compare` that calls a change "helps" or "hurts" only when the interval excludes zero. Its review found the privacy and tool-word issues fixed in the same milestone.
- **Experiment: reasoning leak** ([`reasoning-leak.md`](docs/experiments/reasoning-leak.md)): why does the agent speak its reasoning before tools? A 2x2 with five runs per arm. Reasoning `low` removed the leak (0 vs 27 leaked sentences, p = 0.008) for +58 ms LLM time to first token; a code-spoken "Einen Moment, bitte." brought first speech before tools from 2.1 s to 1.2 s (p50).
- **Experiment: STT language** ([`stt-language.md`](docs/experiments/stt-language.md)): Deepgram `multi` was +8.8 points on 640 synthetic clips, but mislabeled and dropped digits on real accented German, so it was rejected; the stream stays German and switches to English on request.
- **FAQ retrieval** ([`faq-retrieval.md`](docs/experiments/faq-retrieval.md), [`faq-topic-choice.md`](docs/experiments/faq-topic-choice.md)): keyword retrieval missed its bar (82 to 92 % right, up to 28 % false) and was removed; letting the LLM pick the topic and code return the entry reached 100 % right on the second author's questions.
- Decision rules were set before each measurement, and negative results are written up.

## Tracing (optional)

Langfuse tracing is off unless `TRACING_ENABLED=true` (the demo does not set it). When it is on, each call is one trace, with the room SID as the call ID. Inside it: a span per caller turn of speech recognition (audio sent since the last one, cost), a generation per LLM request (model, input/output/cached tokens, cost), one per speech synthesis request (characters, cost), a span per tool call, a `handover` span when the call is handed over and an `outcome` span at the end. The speech, LLM and tool spans have `latency_ms`. Speech costs use public list prices from `tracing/speech_rates.py`, not the account's billing: check them against it.

- **Handover:** the `handover` span carries only a `reason`: `crisis`, `human_request` or `handover_strikes`. Emergency and suicide phrases are deliberately recorded as the same coarse `crisis`, to keep health data out of a third-party processor: the trace does not say which of the two it was.
- **Outcome:** the `outcome` span carries only one label for the whole call. The first that applies wins: `error`, `handover`, `booked` (booked or moved, and not cancelled again), `cancelled`, `message_taken`, `info_given` (an FAQ answer or bookings looked up) or `abandoned` (everything else, including slots offered but not booked).
- **Metadata only by default:** no transcript, prompt, reply or tool argument is sent. `TRACING_CAPTURE_CONTENT=true` adds the transcript, reply and tool arguments and results, and only after masking. Masking does not remove health information, so with content on, what the caller said about their health reaches Langfuse.
- **Masking:** names the caller introduced as their own, dates of birth (digits or words) and long digit runs are masked before spans are created, and again on every span attribute at export. Limit: another person's name said inside a sentence is unknown to the masker, which is why content is off by default.
- **Provider per LLM request:** each `llm` span records which OpenRouter provider served it, because every provider has its own prompt cache and a switch is a cache miss. A thin tap on the response stream reads it and passes every chunk on unchanged.
- **Never breaks a call:** every tracing call is guarded, a failure switches tracing off for that call and logs only the exception class, and the flush at the end has a 5 s limit.
- The credentials are `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` (see `.env.example`). Code: `src/praxis_telefon/tracing/`.

## Run it yourself

Copy `.env.example` to `.env` and fill it in, then:

```
uv sync
uv run pytest                                               # offline, no keys
uv run -m livekit.agents download-files                     # once: VAD + turn-detector weights
uv run python -m praxis_telefon.db.seed                     # once: synthetic data (--reset to recreate)
uv run python -m praxis_telefon.agent.main console          # talk via mic in the terminal
uv run python -m eval.harness.runner --n 5 --max-usd 1.0    # scenario evaluation (paid)
cd web && npm ci && npm test                                # web page and token endpoint
```

## Known limits

- About 1 in 3 German names is misheard by speech recognition. Lookups now match the date of birth exactly and the name by sound (Kölner Phonetik), and never pick one of several similar patients. A name that is misheard beyond what sounds alike still needs the caller to spell it letter by letter, which the agent follows only part of the time (3 of 5 runs in a small test); that case is not solved yet.
- English callers take two turns to switch, because their first line is not understood by the German recognition.
- Turns without a tool get no filler; with reasoning `low` the model sometimes thinks long first (first speech p90 2.5 to 3.4 s).
- The FAQ fact check knows only the FAQ's topics; a practice policy on another subject is not caught.
- In Langfuse, speech recognition and LLM spans show the real duration only as `latency_ms` in the metadata: LiveKit reports them after they finish and Langfuse cannot backdate a span, so their native latency reads about 0. Tool spans have real start and end times.
- Short utterances sometimes come back empty from speech recognition, which can trigger the two-strike handover.

## Links

- GitHub: https://github.com/RohithkumarReddipogula/praxis-telefon
- Portfolio: https://rohithkumarreddipogula.github.io
- Operations layer for this agent: [agent-ops-console](https://github.com/RohithkumarReddipogula/agent-ops-console) ([live demo](https://agent-ops-console-production.up.railway.app))
