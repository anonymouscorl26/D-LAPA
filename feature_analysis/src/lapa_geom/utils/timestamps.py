"""Timestamp utilities for reproducible run naming.

All timestamps in this project use the format YYYY-MM-DD__HH-MM-SS (UTC).
The double-underscore separator distinguishes the date and time components
in directory names without using characters that are problematic on most OSes.
"""

from __future__ import annotations

from datetime import datetime, timezone

TIMESTAMP_FORMAT = "%Y-%m-%d__%H-%M-%S"


def now_str() -> str:
    """Return the current UTC time as a formatted timestamp string.

    Returns:
        String in ``YYYY-MM-DD__HH-MM-SS`` format, e.g. ``'2026-04-26__14-30-00'``.
    """
    return datetime.now(tz=timezone.utc).strftime(TIMESTAMP_FORMAT)


def parse_timestamp(ts: str) -> datetime:
    """Parse a timestamp string produced by ``now_str()``.

    Args:
        ts: A string in ``YYYY-MM-DD__HH-MM-SS`` format.

    Returns:
        A timezone-naive datetime (UTC implied).

    Raises:
        ValueError: If the string does not match TIMESTAMP_FORMAT.
    """
    return datetime.strptime(ts, TIMESTAMP_FORMAT)


def make_run_id(prefix: str = "") -> str:
    """Construct a unique run identifier from an optional prefix and a timestamp.

    Args:
        prefix: Human-readable label prepended to the timestamp.
                If empty, the timestamp alone is returned.

    Returns:
        ``'{prefix}__{timestamp}'`` when prefix is given, else ``'{timestamp}'``.

    Examples:
        >>> make_run_id()
        '2026-04-26__14-30-00'
        >>> make_run_id("exp_lapa_rgb")
        'exp_lapa_rgb__2026-04-26__14-30-00'
    """
    ts = now_str()
    return f"{prefix}__{ts}" if prefix else ts
