# Disaster recovery: what happens today

2026-12-26, livekit-agents 1.8.10. **[R]** reproduced locally, **[C]** read from code. "Demo" =
`DEMO_MODE` on (the cloud agent; browser calls only, no phone number yet).

**STT, LLM or TTS dead after LiveKit's retries** (`agent/failure.py`, both modes): a recorded
German/English apology with 112, then the agent deletes the room [R, no real
room]. One such error is enough. Not deployed yet. No second provider and no alert from the
agent.

| Failure | What happens now | Recovers by itself | Not handled |
|---|---|---|---|
| **LLM down or erroring** | 500 or unreachable: 4 tries, ~4 s of silence; 401: one. Then apology and hang-up [R]. A hanging provider: ~45 s first [C]. | Retries; OpenRouter's own provider routing [C]. | One failed request ends the call. No handover to a person. |
| **TTS fails** | Apology and hang-up [R]. A limit message that cannot be spoken is replaced by it. | Temporary errors: 4 tries if no audio was sent. Refused key or permission: none [C]. | Only ElevenLabs is supported. |
| **Speech recognition drops** | Refused key: apology and hang-up [R]. | The plugin retries first [C]. | A network drop longer than the retries ends the call. Mid-call drop untested. |
| **Database unavailable or corrupt** | At start: missing (seeding off) or corrupt raises [R], so no greeting [C]. Locked: writes fail after 5 s [R]. Deleted mid-call: writes "succeed" and are **lost** [R]. | A missing file is reseeded with synthetic data (cloud) [C]. | A half-seeded file is kept and every search fails [R]. No backup or integrity check. Cloud DB is in `/tmp`: bookings vanish on restart. |
| **Line drops mid-call** | Normal hang-up closes the session. After a network drop the job ends when the room does [C]. | Nothing to resume. Finished writes are kept; transactions prevent half bookings [C]. | No callback, SMS or staff note. A caller may be booked without hearing the confirmation. |
| **Cost spike** | Demo caps: 5 min a call; phone 3 per caller, 15 calls, 45 min a day; web 20 min a day, 60 a month. Outside demo: none [C]. | Daily caps reset at midnight. | Counts reset on restart [R]. Web page ignores `max_seconds`; no per-call spend cap. Cloud tracing was off on 2026-12-22, so the spend alert in `PRODUCTION_GUARDIAN.md` sees nothing unless that changed. |

## Before the fix: TTS with a bad key

Real `run_demo_call` and `build_session` against the real ElevenLabs endpoint with a made-up key
**and voice ID**; fake LLM, no speech recognition, no LiveKit room, audio captured in process.
ElevenLabs refused with **HTTP 403**; no retry.

**What the demo caller experiences:** **0.00 s of audio**, not even the greeting. About 0.2 s
after the greeting is attempted, the agent sets `demo_status=busy` and deletes the room [R].
The web page then says "The demo is busy today, please try again tomorrow" [C], which is wrong
for an outage. A phone caller would get silence, then a disconnect. The attempt still uses demo
quota. The only trace in the app's own events is `demo_tts_failed` in the log.

**With demo mode off:** total silence and **no disconnect**. Three typed turns reached the LLM
and none of the replies was heard. The 4th failure (greeting included) closed the session about
30 s in, with turns 9 s apart, and left the call open [R].

**Not covered:** today's real permissions error (cloud logs were unavailable: agent asleep), a
real browser, phone or LiveKit room, and failure *mid-call*. Still true after the fix [C]: tools
run before their confirmation is spoken, so a booking can be saved and the caller hear only the
apology.

**After the fix,** the same run gives the 17 s apology, then `demo_status=busy`, then
the hang-up, with demo mode on or off [R].
