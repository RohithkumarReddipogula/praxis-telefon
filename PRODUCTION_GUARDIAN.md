# Operating praxis-telefon in production

How the agent is observed once it is live: what is recorded, what it costs,
how quality is measured, what alerts, and what is deliberately not recorded.

Console: https://agent-ops-console-production.up.railway.app
(public demo on synthetic data; the real deployment reads from Langfuse)

---

## What is recorded

Tracing is off by default and enabled per process with `TRACING_ENABLED=true`.
Each call produces one trace, named `praxis-telefon`, with a span per step.

| Span | Carries |
|---|---|
| `call` (root) | call ID, content flag; written at call **start** |
| `llm` | model, input and output tokens, cache reads, cost, serving provider, latency |
| `stt` | model, audio sent, cost, latency |
| `tts` | model, characters, cost, latency |
| `tool:*` | tool name, latency, error if raised |
| `handover` | why the agent handed off to a human |
| `outcome` | how the call ended |

Trace IDs derive from the LiveKit room **SID**, never the room name, because
on SIP calls the room name contains the caller's phone number.

## What is deliberately not recorded

The callers are patients of a medical practice.

- `TRACING_CAPTURE_CONTENT` defaults to **off**. No transcript, no model input
  or output text leaves the process.
- Masking runs twice: at span creation and again at export.
- The export-time masker touches text attributes only, never numeric ones.
- Crisis handovers record `crisis`, not whether it was a medical emergency or
  suicide risk. A trace ID maps to a call and a call maps to a patient, so the
  finer label would put special category health data under GDPR Article 9 into
  a third-party processor. The reviewer needs to know a human must look at the
  call; which kind it was lives in the practice's own records.
- Tracing failures are swallowed and tracing is disabled for that call.
  Observability never takes down the call it is observing.

---

## What a call costs

Measured on trace `36650321258a549c95e7e3bb531437b1`: one console call of about
45 seconds, after speech costs were added in `5e8a442`.

| Part | Quantity | Cost | Share |
|---|---|---|---|
| Speech synthesis | 421 characters, 4 `tts` spans | $0.0168 | 78 % |
| Speech recognition | 44.75 s of audio, 3 `stt` spans | $0.0036 | 17 % |
| Model | 3 `llm` spans | $0.0011 | 5 % |
| **Whole call** | 13 spans | **$0.0215** | 100 % |

An earlier version of this section said about $0.002. That counted model calls
only: speech recognition and synthesis had no cost, and synthesis had no span.

These are public list prices (`tracing/speech_rates.py`), **not checked against
the account's billing**. The Deepgram rate is promotional, and ElevenLabs
credits can cost differently from its API price. One short call is not an
average.

Prompt caching lowers only the model share. The first model call writes the
cache ($0.00083); the two after it read about 6,400 tokens from it ($0.00013 and
$0.00016). Speech synthesis is where the money goes.

Median latency, from the earlier trace `a5afdbec`: **1.6 s**, down from 9.5 s.

---

## How quality is measured

**Offline**, before release. Scored against the appointments table, which is
the system of record, not by a model judging a model.

| | |
|---|---|
| Scenarios | 48 |
| Runs each | 5 |
| Result | **240 of 240 passed** (run of 2026-12-26) |
| Confidence | Wilson and bootstrap intervals |
| Incomplete runs | counted as failures, never discarded |
| Regression tests in CI | **2,698** |

Two approaches were dropped on the evidence. A keyword retrieval step, wrong in
up to 28% of cases, was deleted. A multilingual STT model scored 8.8 points
higher on synthetic audio but failed on accented German in voice tests; it was
rejected as the default and remains available as an opt-in.

**Live**, in production. Every call records one outcome:

`error`, `handover`, `booked`, `cancelled`, `message_taken`, `info_given`,
`abandoned`, resolved in that order. A call that handed off and then booked
counts as a handover, because the handover is what a human needs to see.

Drift is the mix moving. Handovers rising from 8% to 25% of calls says
something broke, without reading a single transcript.

---

## What alerts

| Rule | Fires when |
|---|---|
| Spend | an agent passes its daily budget |
| Handover rate | handovers exceed 20% of a day's calls, minimum 10 calls |

Evaluated at startup and every five minutes, so an alert does not wait for
someone to open the page. Firing alerts show on every page and post to
`ALERT_WEBHOOK_URL` when set, which Slack accepts directly. Each fires once
per day. The minimum call count exists so one handover on a quiet morning does
not read as 100%.

---

## What the tracing caught

Four real faults. Three are fixed, each with a regression test. The third,
provider switching, is found and instrumented but not fixed: pinning the provider
is still open.

**1. A privacy rule corrupting cost values.** The export-time masker matched
any run of eight or more digits, intending phone numbers. It also matched the
cost JSON, so nine of ten model calls lost their recorded cost. Fixed by
masking text attributes only.

**2. The root span lost on interruption.** It was emitted at shutdown, so an
interrupted call left no record at all. Now written at call start. Trade-off
accepted: the root span no longer carries total call length.

**3. Provider switching breaking the prompt cache.** Recording the serving
provider showed requests routed across five backends. Prompt caches are not
shared, so a mid-call switch costs roughly ten times more on input tokens. Not
yet pinned to one provider: there is not enough evidence to justify giving up
failover.

**4. Every step renaming the trace.** Each span set the trace name to its own
name, so a call appeared as `call`, `llm` or `stt` depending on which
observation was read first. Spend landed under the wrong agent and slipped
past its budget. Fixed at the source; the console now takes a run's name from
the trace, falling back to the root span.

---

## Open

- [ ] Pin the serving provider once enough calls have accumulated
- [ ] Authentication on the review queue before it holds real data
- [ ] Alert state is in memory, so a restart re-sends firing alerts

---

This system is traced per call, costed per span, scored against its own
database rather than by a model, alerted on when spend or quality moves, and
it stores none of what the caller said.
