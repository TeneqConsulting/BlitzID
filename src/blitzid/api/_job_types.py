"""Job records, claim data, and store exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from blitzid.exceptions import BlitzIDError


class QueueFullError(BlitzIDError):
    """The queue (global or per-organization) is at capacity."""


class StaleClaimError(BlitzIDError):
    """The claim on a job was lost; the calling worker's result is
    discarded because a re-claimed worker owns the job."""


@dataclass(frozen=True)
class JobSnapshot:
    """One job's state as seen by a status read.

    Attributes:
        status: ``"queued"``, ``"running"``, ``"done"`` (a result
            exists), ``"gone"`` (expired or its read grace elapsed), or
            ``"missing"`` (unknown id, expired past the 2x-TTL registry
            grace window, or — with auth enabled — a job the requesting
            organization does not own).
        result: The stored result dict when status is ``"done"``.
    """

    status: str
    result: dict[str, Any] | None = None


@dataclass(frozen=True)
class ClaimedJob:
    """One job claimed by a worker, with its payload and claim token.

    Attributes:
        job_id: The job identifier.
        image: The uploaded image's raw bytes.
        types: The requested analysis types.
        token: The unique claim token; the worker must pass it to
            :meth:`RedisJobStore.renew` and
            :meth:`RedisJobStore.write_result`, which only succeed for
            the current claim owner.
        org: The owning organization id, or ``None`` for jobs submitted
            without one (self-hosted); used for analytics attribution
            only.
        include_crops: Whether face crops are included in the result.
        include_raw_text: Whether structured results include raw OCR text.
    """

    job_id: str
    image: bytes
    types: list[str]
    token: str
    org: str | None
    include_crops: bool
    include_raw_text: bool
