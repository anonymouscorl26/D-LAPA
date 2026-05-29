"""Tests for timestamp utilities.

Verifies format correctness, parse round-trip, and run ID construction.
"""

from __future__ import annotations

import re
from datetime import datetime

import pytest

from lapa_geom.utils.timestamps import (
    TIMESTAMP_FORMAT,
    make_run_id,
    now_str,
    parse_timestamp,
)

# Compile once for reuse across all tests.
_TS_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}__\d{2}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# Format tests
# ---------------------------------------------------------------------------


def test_now_str_matches_format() -> None:
    ts = now_str()
    assert _TS_REGEX.match(ts), (
        f"Timestamp {ts!r} does not match expected format YYYY-MM-DD__HH-MM-SS"
    )


def test_timestamp_format_constant_matches_regex() -> None:
    """Sanity check: a datetime formatted with TIMESTAMP_FORMAT satisfies _TS_REGEX."""
    example = datetime(2026, 4, 26, 14, 30, 0).strftime(TIMESTAMP_FORMAT)
    assert _TS_REGEX.match(example)
    assert example == "2026-04-26__14-30-00"


# ---------------------------------------------------------------------------
# Parse round-trip
# ---------------------------------------------------------------------------


def test_parse_roundtrip() -> None:
    ts = now_str()
    parsed = parse_timestamp(ts)
    assert isinstance(parsed, datetime)
    # Re-formatting parsed datetime must reproduce the original string.
    assert parsed.strftime(TIMESTAMP_FORMAT) == ts


def test_parse_known_value() -> None:
    ts = "2026-04-26__14-30-00"
    dt = parse_timestamp(ts)
    assert dt.year == 2026
    assert dt.month == 4
    assert dt.day == 26
    assert dt.hour == 14
    assert dt.minute == 30
    assert dt.second == 0


def test_parse_invalid_string_raises() -> None:
    with pytest.raises(ValueError):
        parse_timestamp("not-a-timestamp")


# ---------------------------------------------------------------------------
# make_run_id
# ---------------------------------------------------------------------------


def test_make_run_id_no_prefix_matches_format() -> None:
    run_id = make_run_id()
    assert _TS_REGEX.match(run_id), (
        f"run_id {run_id!r} does not match timestamp format"
    )


def test_make_run_id_with_prefix_structure() -> None:
    prefix = "exp_lapa_rgb"
    run_id = make_run_id(prefix=prefix)
    assert run_id.startswith(f"{prefix}__")
    suffix = run_id[len(f"{prefix}__"):]
    assert _TS_REGEX.match(suffix), (
        f"Suffix {suffix!r} of run_id does not match timestamp format"
    )


def test_make_run_id_empty_prefix_returns_timestamp_only() -> None:
    run_id = make_run_id(prefix="")
    assert _TS_REGEX.match(run_id)
    # Must not have a leading double-underscore.
    assert not run_id.startswith("__")


def test_make_run_id_all_results_match_format() -> None:
    """Multiple calls must all produce well-formed identifiers."""
    for _ in range(10):
        run_id = make_run_id(prefix="run")
        assert "__" in run_id
        suffix = run_id.split("__", 1)[1]
        # suffix is the timestamp part; may contain additional __ separators
        # from the timestamp itself, so check the full pattern on the suffix.
        ts_part = "__".join(run_id.split("__")[1:])
        assert _TS_REGEX.match(ts_part)
