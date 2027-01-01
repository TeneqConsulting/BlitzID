"""Canonical route paths for the versioned HTTP API.

Every endpoint lives under :data:`API_PREFIX`; the hosted API serves
them at ``https://api.blitzid.io/v1/...``. Centralizing the paths keeps
route registration, quota accounting, activity metrics, and the
OpenAPI examples on the same prefix.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

API_PREFIX = "/v1"

ANALYZE_ROUTE = f"{API_PREFIX}/analyze"
JOB_ROUTE = f"{API_PREFIX}/jobs/{{job_id}}"
CROP_ROUTE = f"{API_PREFIX}/crop"
VERIFY_ROUTE = f"{API_PREFIX}/verify"
LIVENESS_CHALLENGE_ROUTE = f"{API_PREFIX}/liveness/challenge"
LIVENESS_SESSION_ROUTE = f"{API_PREFIX}/liveness/session"
HEALTH_ROUTE = f"{API_PREFIX}/health"

#: Job polls and health checks are excluded from activity metrics.
ANALYTICS_EXCLUDED_ROUTES = frozenset({JOB_ROUTE, HEALTH_ROUTE})
#: Job polls consume no quota, usage, or per-minute rate budget.
UNMETERED_ENDPOINTS = frozenset({JOB_ROUTE})


@dataclass(frozen=True)
class UploadRoute:
    """One multipart upload endpoint's shared contract.

    Single source of truth for the body-limit budget, the bounded
    multipart parser's file slots, and the OpenAPI request-body schema
    name, so a route change cannot update one consumer and leave the
    others stale.
    """

    path: str
    schema_name: str
    file_fields: tuple[str, ...]


UPLOAD_ROUTES: Mapping[str, UploadRoute] = MappingProxyType(
    {
        ANALYZE_ROUTE: UploadRoute(ANALYZE_ROUTE, "AnalyzeUpload", ("image",)),
        CROP_ROUTE: UploadRoute(CROP_ROUTE, "CropUpload", ("image",)),
        VERIFY_ROUTE: UploadRoute(VERIFY_ROUTE, "VerifyUpload", ("image1", "image2")),
        LIVENESS_SESSION_ROUTE: UploadRoute(
            LIVENESS_SESSION_ROUTE, "LivenessFrames", ("frame1", "frame2", "frame3")
        ),
    }
)


def file_count_for_path(path: str) -> int:
    """Upload file slots the route parses; keeps the body budget per route."""
    route = UPLOAD_ROUTES.get(path)
    return len(route.file_fields) if route is not None else 1
