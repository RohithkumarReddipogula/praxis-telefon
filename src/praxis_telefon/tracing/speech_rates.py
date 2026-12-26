"""Prices of speech recognition (Deepgram) and synthesis (ElevenLabs) for trace costs.

These are public list prices in USD, not what the account is billed. CHECK EVERY ONE
against the account's actual billing and usage pages before relying on a cost figure:
plan, promotions, included credits and rounding can all differ. Set a rate to None if it is
not known: the span then has its quantity but no cost.
"""

from __future__ import annotations

# Deepgram Nova-3 streaming, monolingual ("de" or "en" stream), pay as you go, per minute
# of audio sent. Source: https://deepgram.com/pricing, read 2026-12-26. A PROMOTIONAL rate
# with no end date on the page (shown as "was $0.0077"). Check against actual billing.
DEEPGRAM_USD_PER_MINUTE: float | None = 0.0048

# The same for STT_LANGUAGE=multi (opt-in experiment). Source and date as above; also
# promotional ("was $0.0092"). Check against actual billing.
DEEPGRAM_MULTI_USD_PER_MINUTE: float | None = 0.0058

# ElevenLabs Flash (the agent uses eleven_flash_v2_5), per character: $0.04 per 1,000.
# Source: https://elevenlabs.io/pricing/api ("Flash / Turbo"), read 2026-12-26. That is the
# API list price; a plan paid in credits deducts them at a plan-specific rate, so the real
# cost per character can differ a lot. Check against actual billing.
ELEVENLABS_USD_PER_CHARACTER: float | None = 0.00004
