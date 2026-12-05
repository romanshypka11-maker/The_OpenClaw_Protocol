"""Shared, session-local event and Ollama message helpers."""
from datetime import datetime, timezone

def to_dict(value):
    """Normalize an Ollama message model or mapping to a plain dictionary."""
    if hasattr(value, 'model_dump'): return value.model_dump(exclude_none=True)
    return dict(value)


def emit(events, kind, **kwargs):
    """Append a UTC-timestamped diagnostic event to the current session."""
    events.append({'time': datetime.now(timezone.utc).isoformat(), 'type': kind, **kwargs})
