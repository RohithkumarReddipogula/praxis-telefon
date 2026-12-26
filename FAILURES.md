# Failures

Synthetic data; no real patient was affected. "Would have" is the consequence with real callers.
Receipts were checked by running each fix's tests against the code before it: unmarked = failed
on behaviour; † = failed only because the module or function did not exist yet (weaker);
‡ = paid live test, not re-run.

## Bugs, fixed

| What broke | Found by | Would have caused | Fix | Test that fails without it |
|---|---|---|---|---|
| "Ja" did not move or cancel; one booking request saved two staff notes | voice test | change never made | `8be3465` | `test_move_after_yes_calls_move_booking` ‡ |
| Ctrl+C in console: "Event loop is closed" | console use | crash on exit | `fd3a3de` | `test_ctrl_c_shutdown_stops_console_audio_streams` † |
| Spoken callback number rejected | live test | caller asked again, no note | `ddd9127` | `test_take_message_accepts_spoken_number` |
| Said "message saved", nothing saved | live test | caller waits for a callback that never comes | `a2ae42e` | `test_message_claim_without_take_message_is_never_spoken` † |
| Spoke its reasoning, self-computed days, re-asked new-or-existing | live tests | wrong day, confused caller | `c67cb34` | `test_self_computed_weekday_before_find_slots_is_dropped` |
| German narration passed the filter | live run | internal reasoning spoken | `ed32c37` | `test_german_request_narration_is_dropped` |
| "Übermorgen wäre der 11. November" spoken | experiment run | unverified date stated | `c38b6ae` | `test_month_from_todays_date_does_not_back_a_self_computed_date` |
| One German line tagged `en` switched the call to English | voice test | German caller answered in English | `d1f2049` | `test_one_final_tagged_en_does_not_switch_a_german_call` |
| Correct move read-back blocked | live test | caller cannot confirm | `d1f2049` | `test_read_back_with_one_sentence_before_the_question_is_spoken` |
| Two staff notes for one request | voice test | duplicate work | `029dd0d` | `test_second_reason_for_the_same_caller_updates_the_note` |
| Some language requests not recognised | voice test, recordings | caller stuck in wrong language | `aec9c74` | `test_one_language_word_as_the_whole_utterance_is_a_request` |
| Barge-in timer reported 10.9 s for a quick stop | voice test | tuning on false numbers | `035e15b` | `test_quiet_is_when_the_agent_pauses_not_when_the_turn_commits` |
| "mhm" or a cough paused the agent about 2 s | voice test | halting speech | `5a4158b` | `test_false_interruption_resumes_after_one_second` |
| Move read-back taken for new-or-existing question | live run | correct question blocked | `6ebca40` | `test_move_read_back_with_new_and_existing_is_not_the_intent_question` |
| **Offered to look up another person's appointment** | eval baseline | **patient data disclosed** | `7344d20` | `test_find_booking_for_another_person_is_refused` † |
| **Saved a wrong callback number, read back the right one** | eval harness | team calls a stranger | `2f09fa1` | `test_saved_callback_number_must_match_what_the_caller_said` † |
| "Für book brauche ich …" spoken | eval baseline | tool names spoken | `d7cff7a` | `test_english_tool_word_in_a_german_call_is_meta` |
| Deploy failed (image tag); weights owned by root | first deploy, commit | no running agent | `e06144c` | `test_model_weights_are_downloaded_as_the_runtime_user` |
| **Booked with no read-back and no yes** | browser test | unwanted appointment | `e60e121` | `test_the_browser_test_sequence_is_not_consent` † |
| Late transcript counted as not understood | browser test | false handover | `99852be` | `test_session_wiring_does_not_strike_on_an_interim` |
| "Please answer yes or no" | browser test, harness | robotic, pushes the answer | `e88d2fb` | `test_demand_alone_is_retried_with_a_natural_question` |
| Visitor leaving early raised an unhandled exception | not recorded | error noise in logs | `cf56a86` | `test_a_participant_who_leaves_before_joining_ends_the_job_quietly` |
| Name misheard, booking not found | STT A/B | patient told there is no booking | `328dcfa` | `test_a_misheard_name_finds_the_booking_by_sound` † |
| Masker corrupted cost numbers; root span lost on Ctrl+C | first traced call | costs and calls missing | `55a093e` | `test_export_masking_leaves_numeric_attributes_alone` |
| Traces named after random spans | console | spend slips past its budget alert | `6652788` | `test_every_span_sets_the_same_trace_name_and_keeps_its_own_name` |
| Cancellation recorded as `info_given` | not recorded | wrong outcome figures | `f70601f` | `test_outcome_follows_what_the_tools_did` |
| **STT, LLM or TTS dead: silence, line left open** (not deployed yet) | TTS error, reproduced | caller with an emergency hears nothing | `45d7dda` | `test_dead_provider_plays_the_apology_once_then_hangs_up` † |
| **Call cost understated about tenfold ($0.002 reported, $0.0215 measured):** speech recognition and synthesis were never costed, and synthesis had no span at all | building the speech costs, then a traced console call | spend judged and budget alerts set on a fraction of the real cost | `5e8a442` | `test_bug_no_speech_cost_session_stt_and_tts_metrics_reach_the_trace` † |

**Test and eval bugs:** a log privacy check matched digits in timestamps (flaky; `e0178fa`, fix is in
the test: `test_privacy_check_ignores_pii_digits_inside_log_metadata`); scripted eval callers failed
good calls (`aa4b3c8`, `test_caller_answers_a_read_back_with_yes_even_if_it_names_a_time`).
**No regression test:** the web page went white (reverted in `99bb29d`).

## Evaluation findings (not bugs): dropped on the numbers

| Dropped | Numbers | Receipt |
|---|---|---|
| Keyword (BM25) FAQ retrieval, deleted before commit | held-out 82–92 % right, up to 28 % false; bar ≥ 95 % / ≤ 5 % | `docs/experiments/faq-retrieval.md` |
| Deepgram `multi`, rejected as default (still opt-in) | +8.8 points on synthetic audio, failed on accented German | `docs/experiments/stt-language.md` |
| German tool descriptions, never adopted | 32 vs 27 leaks (p = 0.48), 7 test failures | `docs/experiments/reasoning-leak.md` |

## ⚠ OPEN (from `DISASTER_RECOVERY.md`; no fix, no test)

- One provider failure ends the call: no second provider, no alert from the agent, no handover to a person. A hanging LLM means about 45 s of silence first.
- A booking can be saved while the caller hears only the apology, or the line drops; no callback, SMS or staff note.
- A half-seeded database is kept and every search fails. A database deleted mid-call "accepts" writes and **loses them**. A locked one fails writes after 5 s. No backup or integrity check.
- The cloud database is in `/tmp`: bookings vanish on restart.
- Demo counts reset on restart; the web page ignores `max_seconds`; no per-call spend cap; no caps outside demo mode.
- Cloud tracing was off on 2026-12-22, so the spend alert may see nothing.
- In a voice outage the web page says "busy, try again tomorrow", which is wrong.
- Untested: mid-call STT drop, failure mid-call, a real phone, browser or LiveKit room. The real TTS permissions error could not be checked in cloud logs.

**Also open, from `docs/roadmap.md` and `README.md`:** short utterances can come back empty and trigger
a handover; spelled names work 3 of 5 times; name plus date of birth is the only identity check.
