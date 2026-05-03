"""
rate_limiter.py — Per-provider request throttling.

Reads RPM limits from env vars and enforces minimum intervals between calls.
Shared across all modules so limits apply globally within a single run.

Env vars:
    ANTHROPIC_RPM   Requests per minute for all Anthropic models (default: 50)
    GOOGLE_RPM      Requests per minute for all Google models (default: 60)
"""

import os
import time

_last_call: dict[str, float] = {}

_DEFAULTS = {
    "anthropic": 50,
    "google": 60,
}


def throttle(provider: str) -> None:
    """Sleep if needed to stay within the configured RPM for the given provider."""
    key = provider.lower()
    env_var = f"{key.upper()}_RPM"
    rpm = float(os.environ.get(env_var, _DEFAULTS.get(key, 60)))
    if rpm <= 0:
        return

    min_interval = 60.0 / rpm
    now = time.time()
    elapsed = now - _last_call.get(key, 0)
    wait = min_interval - elapsed
    if wait > 0:
        time.sleep(wait)

    _last_call[key] = time.time()
