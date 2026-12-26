"""Record the apology that agent/failure.py plays, in the agent's ElevenLabs voice.

``uv run python -m praxis_telefon.agent.record_apology`` (needs ELEVENLABS_API_KEY and
ELEVENLABS_VOICE_ID; costs about 250 characters of credit). Run again after changing
APOLOGY_TEXT or the voice, and commit the file.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.error
import urllib.request
import wave
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv

from praxis_telefon.agent.failure import APOLOGY_PATH, APOLOGY_RATE, APOLOGY_TEXT
from praxis_telefon.agent.main import ELEVENLABS_MODEL

URL = "https://api.elevenlabs.io/v1/text-to-speech"


def record(env: Mapping[str, str], out: Path = APOLOGY_PATH) -> None:
    request = urllib.request.Request(
        f"{URL}/{env['ELEVENLABS_VOICE_ID']}?output_format=pcm_{APOLOGY_RATE}",
        data=json.dumps({"text": APOLOGY_TEXT, "model_id": ELEVENLABS_MODEL}).encode(),
        headers={"xi-api-key": env["ELEVENLABS_API_KEY"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        audio = response.read()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(audio)


def main() -> None:
    load_dotenv()
    try:
        record(os.environ)
    except KeyError as exc:
        sys.exit(f"{exc.args[0]} is not set")
    except urllib.error.HTTPError as exc:
        # ElevenLabs' own reason (e.g. a missing permission); it does not echo the key.
        sys.exit(f"ElevenLabs refused: HTTP {exc.code}: {exc.read().decode(errors='replace')}")
    seconds = APOLOGY_PATH.stat().st_size / (2 * APOLOGY_RATE)
    wav = (
        Path(tempfile.gettempdir()) / "apology.wav"
    )  # a copy to listen to; the repo keeps the raw file
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(APOLOGY_RATE)
        w.writeframes(APOLOGY_PATH.read_bytes())
    print(f"Recorded {seconds:.1f} s to {APOLOGY_PATH}. Listen: afplay {wav}")


if __name__ == "__main__":
    main()
