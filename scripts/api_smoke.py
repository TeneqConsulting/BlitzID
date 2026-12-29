"""HTTP API smoke test — real engines and endpoints, run in-process.

Boots the FastAPI app with real weights (plus the configured LLM
endpoint for the ``structured`` job) and walks the identity flow over
the committed document fixtures: ``/v1/health``, ``/v1/crop``, an advisory
``forensics`` job, a synthetic barcode job, face counts per document type
(passport, driver licenses, ID card), ``/v1/verify`` with and without face
pinning (evidence, alternatives, threshold), ``structured`` and
``consistency`` jobs, and
one full passport job covering picture, OCR, MRZ, structured fields,
and the code-strip cross-check together. This is a smoke test: it loads
every engine and makes network calls, so it is run on demand, not as
part of the pytest suite. It uses an in-process Redis fake and runs
auth-free, so no Redis, Postgres, or API key is needed: the hosted
auth/activity environment (``BLITZID_API_AUTH_REQUIRED``,
``BLITZID_SAAS_DATABASE_URL``) is disabled in-process.

Run example::

    uv run --env-file .env python scripts/api_smoke.py

Exits non-zero if any endpoint misbehaves. The BLITZID_LLM_* trio must
be set (the structured engine is checked in ``/v1/health``).
"""

from __future__ import annotations

import logging
import os
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import cv2
import fakeredis
import numpy as np
import redis
from fastapi.testclient import TestClient

from blitzid.api._app import create_app
from blitzid.api._jobs import RedisJobStore
from blitzid.api._liveness import ChallengeStore

_IMAGES = Path("images")
_PASSPORT = _IMAGES / "td3_passport_specimen.jpg"
_ID_CARD = _IMAGES / "bub_der_personalausweis_kopie.jpg"
_NL_SPECIMEN = _IMAGES / "nl_td1_id_specimen.jpg"
_LICENSES = (
    _IMAGES / "nys_driver_license_sample.webp",
    _IMAGES / "tlc_driver_license_sample.png",
)
_CONFERENCE = _IMAGES / "solvay_conference_1927.jpg"

_AAMVA_SAMPLE = (
    "@\n\x1e\rANSI 636000100102DL00410278ZV03190008DLDAQT64235789\n"
    "DCSSAMPLE\nDDEN\nDACMICHAEL\nDDFN\nDADJOHN\nDDGN\nDCUJR\nDCAD\n"
    "DCBK\nDCDPH\nDBD06062019\nDBB06061986\nDBA12102024\nDBC1\n"
    "DAU068 in\nDAYBRO\nDAG2300 WEST BROAD STREET\nDAIRICHMOND\nDAJVA\n"
    "DAK232690000  \nDCF2424244747474786102204\nDCGUSA\nDCK123456789\n"
    "DDAF\nDDB06062018\nDDC06062020\nDDD1\rZVZVA01\r"
)

_JOB_TIMEOUT = 180.0
_POLL_INTERVAL = 0.2


def _upload(path: Path) -> tuple[str, bytes, str]:
    return (path.name, path.read_bytes(), "application/octet-stream")


def _poll(client: TestClient, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + _JOB_TIMEOUT
    while time.monotonic() < deadline:
        response = client.get(f"/v1/jobs/{job_id}")
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        if body["status"] in ("done", "failed"):
            assert body["status"] == "done", body
            return body
        time.sleep(_POLL_INTERVAL)
    raise AssertionError(f"job {job_id} did not finish within {_JOB_TIMEOUT:.0f}s")


def _submit_job(client: TestClient, path: Path, types: str) -> dict[str, Any]:
    response = client.post(
        "/v1/analyze", files={"image": _upload(path)}, data={"types": types}
    )
    assert response.status_code == 202, response.text
    return _poll(client, response.json()["job_id"])


def _section(body: dict[str, Any], name: str) -> dict[str, Any]:
    """Return one job section, failing with its error when it holds one."""
    section: dict[str, Any] = body[name]
    if "error" in section:
        error = section["error"]
        detail = error.get("message", error) if isinstance(error, dict) else error
        raise AssertionError(f"{name} section failed: {detail}")
    return section


def _check_forensics_job(client: TestClient) -> None:
    """Run advisory classical tamper signals on an ID-card specimen."""
    print("— forensics (advisory tamper signals) —")
    body = _submit_job(client, _ID_CARD, "forensics")
    section = _section(body, "forensics")
    assert "advisory" not in section
    assert isinstance(section["flagged"], bool)
    assert section["width"] > 0 and section["height"] > 0
    assert section["metadata"]["format"] == "JPEG"
    for name in ("copy_move", "ela", "jpeg_grid"):
        assert name in section
    print(
        f"  flagged={section['flagged']} "
        f"copy_move={section['copy_move']['inliers']} "
        f"ela={section['ela']['ratio']:.2f}"
    )


def _check_health(client: TestClient) -> None:
    print("— /v1/health —")
    response = client.get("/v1/health")
    assert response.status_code == 200, response.text
    body = response.json()
    print(f"  models: {body['models']}")
    assert (body["status"], body["redis"]) == ("ok", True), body
    for name in (
        "face",
        "verify",
        "attributes",
        "antispoof",
        "ocr",
        "mrz",
        "barcode",
        "structured",
        "consistency",
        "forensics",
    ):
        assert body["models"].get(name) is True, f"engine(s) missing: {body['models']}"
    assert body["models"].get("crop") in (True, False)
    if "jobs" in body:
        assert {"queued", "running", "results_pending_claim"} <= set(body["jobs"])
    assert (body["version"], body.get("revision")) == (
        version("blitzid"),
        os.environ.get("BLITZID_BUILD_REVISION") or None,
    ), "release metadata mismatch"
    assert client.get("/openapi.json").json()["info"]["version"] == body["version"]
    print(f"  version={body['version']} revision={body.get('revision')}")


def _check_crop(client: TestClient) -> None:
    print("— /v1/crop (ID card) —")
    response = client.post(
        "/v1/crop",
        files={"image": _upload(_ID_CARD)},
        data={"side": "front"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    crop = body["crop"]
    print(
        f"  verdict={body['verdict']} size={crop['width']}x{crop['height']} "
        f"face_found={body['checks']['face_present'].get('found')}"
    )
    assert crop["width"] > 0 and crop["height"] > 0, body
    assert crop["base64"], "canonical crop missing"
    assert body["verdict"] in {"pass", "warn", "reject"}, body
    assert body["checks"], "quality checks missing"


def _check_barcode_job(client: TestClient) -> None:
    print("— barcode job (synthetic AAMVA PDF417) —")
    import zxingcpp

    symbol = np.asarray(
        zxingcpp.create_barcode(
            _AAMVA_SAMPLE, format=zxingcpp.BarcodeFormat.PDF417
        ).to_image()
    )
    ok, png = cv2.imencode(".png", symbol)
    assert ok, "could not encode barcode image"
    response = client.post(
        "/v1/analyze",
        files={"image": ("barcode.png", png.tobytes(), "image/png")},
        data={"types": "barcode"},
    )
    assert response.status_code == 202, response.text
    body = _poll(client, response.json()["job_id"])
    record = _section(body, "barcode")["record"]
    print(
        f"  AAMVA v{record['aamva_version']} {record['issuer_id']} "
        f"{record['license_number']} {record['family_name']}"
    )
    assert "symbology" not in record, record
    assert record["license_number"] == "T64235789", record
    assert record["family_name"] == "SAMPLE", record


def _check_face_counts(client: TestClient) -> None:
    """Report how many portraits each document type presents.

    The count decides how careful callers must be: one portrait means
    auto-selection is safe, two (a main photo plus a faint ghost
    portrait) means the caller should pin the face it wants.
    """
    print("— faces per document type —")
    for path in (_PASSPORT, *_LICENSES, _ID_CARD):
        faces = _section(_submit_job(client, path, "face"), "face")["faces"]
        scores = [round(face["confidence"], 2) for face in faces]
        print(f"  {path.name}: {len(faces)} face(s), confidences={scores}")
        if path in (_PASSPORT, _ID_CARD):
            assert faces, f"{path.name}: expected at least one portrait"


def _verify(
    client: TestClient,
    image1: Path,
    image2: Path,
    data: dict[str, str] | None = None,
) -> dict[str, Any]:
    response = client.post(
        "/v1/verify",
        files={"image1": _upload(image1), "image2": _upload(image2)},
        data=data,
    )
    assert response.status_code == 200, response.text
    return cast("dict[str, Any]", response.json())


def _check_verify_auto(client: TestClient) -> None:
    print("— /v1/verify (passport portrait vs itself) —")
    body = _verify(client, _PASSPORT, _PASSPORT)
    print(f"  verified={body['verified']} similarity={body['similarity']:.3f}")
    print(
        f"  face1 bbox={body['faces']['image1']['bbox']}, "
        f"alternatives={len(body['faces']['image1']['alternatives'])}"
    )
    assert body["verified"] is True, body
    assert body["similarity"] > 0.9, body
    assert body["faces"]["image1"]["crop_base64"], "evidence crop missing"
    assert body["faces"]["image2"]["crop_base64"], "evidence crop missing"


def _check_verify_pinned(client: TestClient) -> None:
    print("— /v1/verify (two people from the conference photo, pinned) —")
    faces = _section(_submit_job(client, _CONFERENCE, "face"), "face")["faces"]
    assert len(faces) >= 2, f"need two faces for the pinning check: {len(faces)}"
    first, second = faces[0]["bbox"], faces[1]["bbox"]
    pinned = {
        "face1_bbox": ",".join(str(v) for v in first),
        "face2_bbox": ",".join(str(v) for v in second),
    }
    body = _verify(client, _CONFERENCE, _CONFERENCE, pinned)
    print(
        f"  compared image1={body['faces']['image1']['bbox']} "
        f"vs image2={body['faces']['image2']['bbox']}, "
        f"similarity={body['similarity']:.3f} verified={body['verified']}"
    )
    assert (
        body["faces"]["image1"]["bbox"] == first
        and body["faces"]["image2"]["bbox"] == second
    ), body
    assert len(body["faces"]["image1"]["alternatives"]) == len(faces) - 1, body[
        "faces"
    ]["image1"]
    assert len(body["faces"]["image2"]["alternatives"]) == len(faces) - 1, body[
        "faces"
    ]["image2"]
    assert body["verified"] is False, body
    relaxed = _verify(client, _CONFERENCE, _CONFERENCE, {**pinned, "threshold": "-1"})
    print(f"  same pair at threshold=-1: verified={relaxed['verified']}")
    assert relaxed["verified"] is True, relaxed
    assert relaxed["threshold"] == -1.0, relaxed


def _check_structured_job(client: TestClient) -> None:
    print("— structured extraction job (ID card) —")
    record = _section(_submit_job(client, _ID_CARD, "structured"), "structured")[
        "record"
    ]
    fields = record["fields"]
    print(f"  document_type={record['document_type']}, fields={len(fields)}")
    for name, field in list(fields.items())[:5]:
        print(f"    {name}: {field['value']} (conf={field['confidence']})")
    assert record["document_type"] == "id", record
    assert fields, "no fields extracted"


def _check_consistency_job(client: TestClient) -> None:
    print("— consistency job (TD1 specimen) —")
    section = _section(_submit_job(client, _NL_SPECIMEN, "consistency"), "consistency")
    for row in section["comparisons"]:
        print(
            f"  {row['field']}: {row['verdict']} "
            f"(code={row['code_value']!r} printed={row['printed_value']!r})"
        )
    for row in section["photo_comparisons"]:
        print(
            f"  photo {row['field']}: {row['verdict']} "
            f"(doc={row['document_value']!r} photo={row['photo_value']!r})"
        )
    verdicts = {row["field"]: row["verdict"] for row in section["comparisons"]}
    strict = ["document_number", "date_of_birth", "date_of_expiry", "sex"]
    assert all(verdicts[field] == "match" for field in strict), verdicts
    assert verdicts["surname"] in ("match", "partial"), verdicts
    assert verdicts["given_names"] in ("match", "partial"), verdicts


def _check_attributes_job(client: TestClient) -> None:
    print("— attributes job (ID card portrait) —")
    faces = _section(_submit_job(client, _ID_CARD, "attributes"), "attributes")["faces"]
    assert faces, "no face found"
    first = faces[0]
    print(f"  age={first['age']} sex={first['sex']}")
    assert first["age"] and first["sex"], first


def _check_antispoof_job(client: TestClient) -> None:
    print("— antispoof job (ID card portrait) —")
    faces = _section(_submit_job(client, _ID_CARD, "antispoof"), "antispoof")["faces"]
    assert faces, "no face found"
    first = faces[0]
    print(f"  live={first['live_score']}")
    assert 0.0 <= first["live_score"] <= 1.0, first


def _check_liveness_session(
    client: TestClient, files: dict[str, tuple[str, bytes, str]], action: str
) -> None:
    """Check geometric motion only; resized stills are not a PAD test."""
    response = client.post("/v1/liveness/challenge")
    assert response.status_code == 200, response.text
    challenge = response.json()
    assert (challenge["action"], challenge["expires_in_seconds"]) == (
        action,
        120,
    ), challenge
    data = {"challenge_id": challenge["challenge_id"]}
    response = client.post("/v1/liveness/session", data=data, files=files)
    assert response.status_code == 200, response.text
    body = response.json()
    print(
        f"  action={action} live={body['live']} "
        f"{body['check']['metric']}={body['check']['value']} "
        f"threshold={body['check']['threshold']}"
    )
    assert (body["action"], body["live"]) == (action, action == "move_closer"), body
    assert [frame["frame"] for frame in body["frames"]] == [1, 2, 3], body
    assert "signed_nose_shift" in body, body
    assert (body["reason"] is None) is body["live"], body
    assert body["check"]["metric"] in {
        "nose_shift",
        "mouth_ratio_change",
        "size_ratio",
    }
    replay = client.post("/v1/liveness/session", data=data, files=files)
    assert replay.status_code == 410, replay.text


def _check_liveness(client: TestClient) -> None:
    print("— /v1/liveness (zoom frames vs each challenge) —")
    img = cv2.imread(str(_ID_CARD))
    assert img is not None, f"unreadable fixture: {_ID_CARD}"
    zooms = [cv2.resize(img, None, fx=scale, fy=scale) for scale in (1.0, 1.2, 1.5)]
    files = {
        name: (f"{name}.png", cv2.imencode(".png", frame)[1].tobytes(), "image/png")
        for name, frame in zip(("frame1", "frame2", "frame3"), zooms, strict=True)
    }
    for index, action in enumerate(("turn_head", "smile", "move_closer")):
        with patch("blitzid.api._liveness.secrets.randbelow", return_value=index):
            _check_liveness_session(client, files, action)


def _check_passport_scenario(client: TestClient) -> None:
    """One job over the whole passport: picture, printed text, code strip.

    The serial assert is deliberately soft: the printed serial is the
    noisiest extraction (a small glyph run through the LLM), so the
    smoke only requires it to have been compared.
    """
    print("— passport scenario (picture + OCR + MRZ + structured + consistency) —")
    body = _submit_job(client, _PASSPORT, "face,ocr,mrz,structured,consistency")
    faces = _section(body, "face")["faces"]
    lines = _section(body, "ocr")["lines"]
    record = _section(body, "mrz")["record"]
    printed = _section(body, "structured")["record"]
    report = _section(body, "consistency")
    print(f"  picture: {len(faces)} portrait(s)")
    print(f"  printed text: {len(lines)} OCR line(s)")
    print(
        f"  code strip: {record['mrz_type']} {record['document_number']} "
        f"birth={record['birth_date']} expiry={record['expiry_date']}"
    )
    fields = printed["fields"]
    print(f"  structured: {printed['document_type']}, {len(fields)} field(s)")
    verdicts = {row["field"]: row["verdict"] for row in report["comparisons"]}
    photo = {row["field"]: row["verdict"] for row in report["photo_comparisons"]}
    print(f"  consistency: {verdicts} consistent={report['consistent']}")
    print(f"  photo: {photo}")
    assert faces, "passport portrait not found"
    assert lines, "no printed text read"
    assert record["mrz_type"] == "TD3", record
    assert record["document_number"], record
    assert printed["fields"], "no printed fields extracted"
    assert verdicts["document_number"] != "unavailable", verdicts
    assert verdicts["date_of_birth"] != "unavailable", verdicts


def main() -> None:
    """Run the smoke test and exit non-zero on failure."""
    if not __debug__:
        raise AssertionError("Run smoke tests without Python optimization (-O).")
    os.environ["BLITZID_API_AUTH_REQUIRED"] = "0"
    os.environ["BLITZID_SAAS_DATABASE_URL"] = ""
    logging.basicConfig(level=logging.WARNING)
    store = RedisJobStore(
        cast("redis.Redis", fakeredis.FakeStrictRedis()),
        ttl_seconds=900,
        max_queued=50,
        lease_seconds=120,
    )
    challenges = ChallengeStore(fakeredis.FakeRedis(decode_responses=True))
    with TestClient(create_app(store=store, challenges=challenges)) as client:
        _check_health(client)
        _check_crop(client)
        _check_forensics_job(client)
        _check_barcode_job(client)
        _check_face_counts(client)
        _check_verify_auto(client)
        _check_verify_pinned(client)
        _check_structured_job(client)
        _check_consistency_job(client)
        _check_attributes_job(client)
        _check_antispoof_job(client)
        _check_liveness(client)
        _check_passport_scenario(client)
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
