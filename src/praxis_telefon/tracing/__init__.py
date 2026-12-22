"""Langfuse tracing, one trace per call. Off unless TRACING_ENABLED (see attach.py)."""

from praxis_telefon.tracing.attach import attach_tracing

__all__ = ["attach_tracing"]
