"""Mask patient names and dates of birth before anything goes to Langfuse.

Two layers use the same ``Masker``:
- the recorder masks every string it hands to Langfuse (only with TRACING_CAPTURE_CONTENT;
  without it no text is sent at all, only numbers and labels);
- ``otel_hook`` re-masks every string span attribute at export time, as a second line of
  defence. If masking fails, the text is replaced, never sent as it was.

What is masked: names the caller introduced as their own (``caller_identity``), values of
tool arguments called name/date of birth/number, dates of birth in digits or words, and
long digit runs (phone numbers). Limit: a third party's name said inside a sentence is not
known to the masker; that is why text capture is off by default.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from praxis_telefon.agent.caller_identity import self_names

MASK = "[masked]"
MASK_NAME = "[name]"
MASK_DOB = "[date of birth]"
MASK_NUMBER = "[number]"

# Tool argument fields whose whole value is personal.
PERSONAL_KEYS = frozenset(
    {"patient_name", "caller_name", "name", "date_of_birth", "dob", "callback_number", "phone"}
)

_MONTHS = (
    r"jan(?:uar|uary)?|feb(?:ruar|ruary)?|m[äa]e?rz|march|apr(?:il)?|mai|may|jun[ei]?|juni|"
    r"jul[iy]?|aug(?:ust)?|sep(?:t(?:ember)?)?|okt(?:ober)?|oct(?:ober)?|nov(?:ember)?|"
    r"dez(?:ember)?|dec(?:ember)?"
)
_NUM_WORDS = (
    r"(?:ein|zwei|drei|vier|f[üu]nf|sechs|sieben|acht|neun|zehn|elf|zw[öo]lf|hundert|"
    r"tausend|zwanzig|drei[ßs]ig|vierzig|f[üu]nfzig|sechzig|siebzig|achtzig|neunzig|"
    r"nineteen|twenty|hundred|thousand|eighty|ninety|seventy|sixty|fifty|forty|thirty)"
)
_FLAGS = re.IGNORECASE
_DOB_PATTERNS = (
    # 12.03.1980, 12/3/80, 12-03-1980
    re.compile(r"\b\d{1,2}\s?[./-]\s?\d{1,2}\s?[./-]\s?(?:\d{4}|\d{2})\b"),
    # 1980-03-12
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b"),
    # 12. März 1980, 12 March 80, March 12th, 1980
    re.compile(
        rf"\b\d{{1,2}}(?:st|nd|rd|th)?\.?\s+(?:{_MONTHS})\w*\.?,?\s+(?:\d{{4}}|\d{{2}})\b", _FLAGS
    ),
    re.compile(
        rf"\b(?:{_MONTHS})\w*\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+(?:\d{{4}}|\d{{2}})\b", _FLAGS
    ),
    # spoken: "zwölfter März neunzehnhundertachtzig", "twelfth of March nineteen eighty"
    re.compile(
        rf"\b[\wäöüß]+\s+(?:of\s+)?(?:{_MONTHS})\w*\s+(?:[\wäöüß-]*{_NUM_WORDS}[\wäöüß-]*)"
        rf"(?:\s+[\wäöüß-]*{_NUM_WORDS}[\wäöüß-]*){{0,2}}",
        _FLAGS,
    ),
    # whatever follows "geboren am" / "born on" / "date of birth" up to the sentence end
    re.compile(
        r"\b(?:geboren am|geb\. am|geburtsdatum(?: ist)?|born on|date of birth(?: is)?)"
        r"\s+[^.!?\n]{1,40}",
        _FLAGS,
    ),
)
_LONG_DIGITS = re.compile(r"(?<![\w])\+?\d[\d\s/-]{6,}\d(?![\w])")


class NameRegistry:
    """Names the caller introduced, per trace. Shared by the recorder and the export hook,
    which runs on another thread, so access is locked."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._names: dict[str, set[str]] = {}

    def learn(self, trace_id: str, caller_texts: Iterable[str]) -> None:
        keys = self_names(caller_texts)  # casefolded full names
        words: set[str] = set()
        for key in keys:
            words.add(key)
            words.update(part for part in key.split() if len(part) >= 3)
        if words:
            with self._lock:
                self._names.setdefault(trace_id, set()).update(words)

    def names(self, trace_id: str | None) -> frozenset[str]:
        with self._lock:
            return frozenset(self._names.get(trace_id or "", ()))

    def forget(self, trace_id: str) -> None:
        with self._lock:
            self._names.pop(trace_id, None)


class Masker:
    def __init__(self, registry: NameRegistry) -> None:
        self._registry = registry

    def text(self, value: str, trace_id: str | None = None) -> str:
        out = value
        for pattern in _DOB_PATTERNS:
            out = pattern.sub(MASK_DOB, out)
        out = _LONG_DIGITS.sub(MASK_NUMBER, out)
        names = sorted(self._registry.names(trace_id), key=len, reverse=True)
        for name in names:
            out = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", MASK_NAME, out, flags=_FLAGS)
        return out

    def value(self, value: Any, trace_id: str | None = None, *, key: str = "") -> Any:
        """Mask any JSON-like value. Never raises: on failure the value becomes ``[masked]``."""
        try:
            return self._value(value, trace_id, key)
        except Exception:
            return MASK

    def _value(self, value: Any, trace_id: str | None, key: str) -> Any:
        if key.lower() in PERSONAL_KEYS and value is not None:
            return MASK
        if isinstance(value, str):
            return self.text(value, trace_id)
        if isinstance(value, Mapping):
            return {str(k): self._value(v, trace_id, str(k)) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [self._value(v, trace_id, "") for v in value]
        return value

    def json_text(self, raw: str, trace_id: str | None = None) -> str:
        """Mask a JSON string (tool arguments); non-JSON is masked as plain text."""
        try:
            return json.dumps(self._value(json.loads(raw), trace_id, ""), ensure_ascii=False)
        except Exception:
            return str(self.value(raw, trace_id))


def otel_hook(masker: Masker) -> Any:
    """The ``mask_otel_spans`` function for ``Langfuse(...)``. Masks every string attribute
    of every span in the batch. A failure on one span deletes that span's attributes that
    can hold text (input, output, metadata); it never lets the batch through unmasked."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    def hook(*, params: Any) -> Any:
        patches: dict[Any, Any] = {}
        for identifier, span in params.spans.items():
            try:
                trace_id = _hex(getattr(identifier, "trace_id", None))
                changed: dict[str, Any] = {}
                for key, val in span.attributes.items():
                    if isinstance(val, str) and _holds_text(key):
                        masked = masker.text(val, trace_id)
                        if masked != val:
                            changed[key] = masked
                if changed:
                    patches[identifier] = OtelSpanPatch(set_attributes=changed)
            except Exception:
                patches[identifier] = OtelSpanPatch(
                    delete_attributes=tuple(
                        k
                        for k in span.attributes
                        if "input" in k or "output" in k or "metadata" in k
                    ),
                    set_attributes={"masking.failed": True},
                )
        return MaskOtelSpansResult(span_patches=patches)

    return hook


_TEXT_KEYS = (".input", ".output", ".metadata", "status_message")


def _holds_text(key: str) -> bool:
    """Only attributes that can hold text are masked. Numeric ones (cost, usage, model
    parameters) must stay intact: masking a long digit run in the cost JSON made Langfuse
    drop the cost (first real console call, 2026-12-22)."""
    return key.startswith("langfuse.") and any(part in key for part in _TEXT_KEYS)


def _hex(trace_id: Any) -> str | None:
    if isinstance(trace_id, int):
        return f"{trace_id:032x}"
    return str(trace_id) if trace_id else None
