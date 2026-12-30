"""Redis keys and pure value helpers for the job store."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any, cast

QUEUE_KEY = "blitzid:queue"
PROCESSING_KEY = "blitzid:processing"
JOB_PREFIX = "blitzid:job:"
STATUS_PREFIX = "blitzid:status:"
RESULT_PREFIX = "blitzid:result:"
RESULT_GRACE_PREFIX = "blitzid:resultgrace:"
CLAIM_PREFIX = "blitzid:claim:"
OWNER_PREFIX = "blitzid:owner:"
#: How long a finished result stays readable after its first read.
RESULT_GRACE_SECONDS = 60
SUBMITTED_KEY = "blitzid:submitted"
RESULTS_KEY = "blitzid:results"
#: Hash of organization id -> queued job count, paired with one
#: ``QUEUED_ORG_PREFIX`` marker per counted job (see
#: ``max_queued_per_org``). The payload keeps its ``org`` field so a
#: requeue after claim can recreate the marker.
ORG_QUEUE_KEY = "blitzid:orgqueued"
#: Per-job marker for the queued counter; exists iff the id is counted in
#: ``ORG_QUEUE_KEY``. Deleted atomically with the matching decrement; no
#: TTL, so a long-queued job cannot outlive its accounting.
QUEUED_ORG_PREFIX = "blitzid:queuedorg:"


def _text(value: Any) -> str:
    """Decode bytes-typed Redis replies into str."""
    return value.decode() if isinstance(value, bytes) else value


def _grace_ttl(remaining: int) -> int:
    """Grace-window TTL bounded by the result key's remaining lifetime."""
    if remaining < 0:
        return RESULT_GRACE_SECONDS
    return min(RESULT_GRACE_SECONDS, max(1, remaining))


def _result_with_expiry(raw: str, ttl_seconds: int) -> dict[str, Any]:
    """Decode a stored result and report its actual remaining expiry."""
    result = cast(dict[str, Any], json.loads(raw))
    if "expires_at" in result:
        result["expires_at"] = (
            datetime.now(UTC) + timedelta(seconds=ttl_seconds)
        ).isoformat()
    return result


def _blocking_seconds(timeout: float) -> int:
    """Whole seconds ``BLMOVE`` may block.

    Redis treats a zero blocking timeout as "block forever", so a
    fractional request is clamped up to one second instead of hanging
    the caller.
    """
    return max(1, int(timeout))
