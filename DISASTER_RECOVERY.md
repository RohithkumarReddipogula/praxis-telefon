# Disaster recovery: what happens today

2026-12-26, livekit-agents 1.8.10. **[R]** reproduced locally, **[C]** read from code. "Demo" =
`DEMO_MODE` on (the cloud agent; browser calls only, no phone number yet).

**Everywhere:** no recorded fallback, no second provider configured, no alert from the agent.
When LiveKit gives up on a provider it closes the *session* but does **not** hang up: the caller
stays on a silent, open call, and the demo's 5-minute cut-off no longer works [R+C].

| Failure | What happens now | Recovers by itself | Not handled |
|---|---|---|---|
| **LLM down or erroring** | Greeting plays; each turn after it is silence. 500 or unreachable: 4 tries, ~4 s; 401: one. 4th failed turn closes the session [R]. A hanging provider: ~45 s a turn [C]. | Retries; OpenRouter's own provider routing [C]. A spoken reply resets the count. | No "please hold", handover or hang-up. Fixed emergency messages work only until the session closes [C]. |
| **TTS fails** | See below. Only the demo reacts, by hanging up. | Temporary errors: 4 tries if no audio was sent. Refused key or permission: none [C]. | Emergency and suicide messages are silent too. Only ElevenLabs is supported. |
| **Speech recognition drops** | Refused key: session closed in under 3 s; call left open, **demo included** [R]. | Stream is recreated; a transcript resets the count [C]. Speech in the gap is probably lost. | The agent is deaf, emergency detection included, and says nothing. Mid-call network drop untested. |
| **Database unavailable or corrupt** | At start: missing (seeding off) or corrupt raises [R], so no greeting [C]. Locked: writes fail after 5 s [R]. Deleted mid-call: writes "succeed" and are **lost** [R]. | A missing file is reseeded with synthetic data (cloud) [C]. | A half-seeded file is kept and every search fails [R]. No backup or integrity check. Cloud DB is in `/tmp`: bookings vanish on restart. |
| **Line drops mid-call** | Normal hang-up closes the session. After a network drop the job ends when the room does [C]. | Nothing to resume. Finished writes are kept; transactions prevent half bookings [C]. | No callback, SMS or staff note. A caller may be booked without hearing the confirmation. |
| **Cost spike** | Demo caps: 5 min a call; phone 3 per caller, 15 calls, 45 min a day; web 20 min a day, 60 a month. Outside demo: none [C]. | Daily caps reset at midnight. | Counts reset on restart [R]. Web page ignores `max_seconds`; no per-call spend cap. Cloud tracing was off on 2026-12-22, so the spend alert in `PRODUCTION_GUARDIAN.md` sees nothing unless that changed. |

## Reproduction: TTS with a bad key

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
real browser or phone, and failure *mid-call*. Mid-call risk [C]: tools run before their
confirmation is spoken, so a booking can be saved and the demo hang up before the caller hears it.
