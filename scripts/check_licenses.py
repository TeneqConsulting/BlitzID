"""License gate: every installed dependency must hold a permitted license.

Run against the full dependency set (all extras) in CI::

    uv sync --all-extras
    uv run --no-sync python scripts/check_licenses.py

A package fails the gate when its declared license is not on the
allowlist, or when it declares no license at all and has no reviewed
override entry. Permissive licenses only: this project is distributed
for a fee, so copyleft (GPL/AGPL/SSPL) and non-commercial
(CC-BY-NC, research-only model licenses) fail the gate. The one
documented exception is psycopg's LGPL-3.0-only (dynamic linking, no
distribution — see pyproject.toml).
"""

from __future__ import annotations

import fnmatch
import re
import sys
from importlib.metadata import Distribution, distributions

#: License names/identifiers permitted for runtime dependencies. Patterns
#: are matched (case-insensitive, fnmatch) against each atom of the
#: declared license; compound SPDX expressions ("MIT OR Apache-2.0")
#: are split, and every atom must be permitted.
ALLOWED_LICENSE_PATTERNS = (
    "mit",
    "mit license",
    "mit-cmu",
    "apache*",
    "apache software license",
    "the apache software license",
    "apache-2.0*",
    "bsd",
    "bsd license",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "isc license",
    "psf",
    "psf-2.0",
    "python software foundation license",
    "mpl-2.0",
    "mpl-2.0*",
    "mpl 2.0*",
    "mozilla public license 2.0*",
    "zpl-2.1",
    "zpl*",
    "python-2.0.1",
    "0bsd",
    "zlib",
    "unlicense",
    "the unlicense",
    "cc0*",
    "public domain",
    "historical permission notice and disclaimer (hpnd)*",
    "cnri*",
    # Documented exception: dynamic linking, nothing is distributed.
    "lgpl-3.0-only",
    "gnu lesser general public license v3 (lgplv3)*",
    "gnu lesser general public license v3.0 only",
)

#: Packages whose declared license string is verifiably permissive but
#: non-standard; the reviewed rewrite is gated instead. Every entry
#: needs a one-line justification and a re-review on version bumps.
REVIEWED_LABEL_OVERRIDES = {
    # pypdfium2: own code BSD-3-Clause / Apache-2.0; bundles PDFium
    # (BSD-3-Clause). "dependency licenses" in the field covers that
    # bundle. See THIRD_PARTY_NOTICES.md.
    "pypdfium2": "BSD-3-Clause AND Apache-2.0",
}

#: Packages that ship no license metadata in the wheel (the field is
#: optional) — reviewed once against their source repository. A new
#: version with different terms must be re-reviewed here.
NO_METADATA_LICENSES = {
    # fastapi/starlette emit license only via their repositories
    "fastapi": "MIT",
    "starlette": "BSD-3-Clause",
    "pydantic": "MIT",
    "pydantic-core": "MIT",
    "pydantic-settings": "MIT",
    "numpy": "BSD-3-Clause",
    "opencv-python-headless": "Apache-2.0",
    "openvino": "Apache-2.0",
    "zxing-cpp": "Apache-2.0",
    "rapidocr": "Apache-2.0",
    "langfuse": "MIT",
    "openai": "Apache-2.0",
    "tiktoken": "MIT",
    "httpx2": "BSD-3-Clause",
    "httpcore2": "BSD-3-Clause",
    "logfire-api": "MIT",
    "genai-prices": "MIT",
    "annotated-doc": "MIT",
    "python-discovery": "MIT",
    "ast_serialize": "MIT",
    "librt": "MIT",
    "griffelib": "ISC",
    "pillow": "MIT-CMU",
    "platformdirs": "MIT",
    "typing-extensions": "PSF",
    "jiter": "MIT",
    "wrapt": "BSD-2-Clause",
    "pygments": "BSD-2-Clause",
    "shapely": "BSD-3-Clause",
    "pytz": "MIT",
    "six": "MIT",
    "python-dateutil": "Apache-2.0 / BSD-3-Clause",
    "contextlib2": "PSF",
}

#: Distributions expected in the full sync; the gate fails if the
#: environment looks partial (guards against silently checking a
#: half-populated venv).
MIN_DISTRIBUTIONS = 60

_CLASSIFIER_RE = re.compile(r"License :: (?:OSI Approved :: )?(.+)")
_COMPOUND_RE = re.compile(r"\s+(?:AND|OR|and|or)\s+")


def _declared_license(dist: Distribution) -> str:
    """Best-effort license label from wheel metadata, '' when absent."""
    expression = (dist.metadata.get("License-Expression") or "").strip()
    if expression:
        return expression
    raw = (dist.metadata.get("License") or "").strip()
    if raw and len(raw) < 80 and "\n" not in raw:
        return raw
    names = []
    for classifier in dist.metadata.get_all("Classifier", []) or []:
        match = _CLASSIFIER_RE.match(classifier)
        if match:
            names.append(match.group(1))
    return ", ".join(names)


def _atoms(license_label: str) -> list[str]:
    """Split a (possibly compound) license label into its SPDX atoms."""
    label = license_label.lower().replace("osi approved ::", " ").strip()
    return [atom.strip() for atom in _COMPOUND_RE.split(label) if atom.strip()]


def _permitted(license_label: str) -> bool:
    """Whether every atom of *license_label* matches an allowed pattern."""
    atoms = _atoms(license_label)
    return bool(atoms) and all(
        any(fnmatch.fnmatch(atom, pattern) for pattern in ALLOWED_LICENSE_PATTERNS)
        for atom in atoms
    )


def _license_failure(name: str, dist: Distribution) -> str | None:
    """Failure message for one distribution, None when its license is allowed."""
    label = _declared_license(dist)
    if name.lower() in REVIEWED_LABEL_OVERRIDES:
        label = REVIEWED_LABEL_OVERRIDES[name.lower()]
    elif not label:
        reviewed = NO_METADATA_LICENSES.get(name.lower(), "")
        if not reviewed:
            return f"{name}: no license metadata and no reviewed entry"
        if not _permitted(reviewed):
            return f"{name}: override says {reviewed!r}, not permitted"
        return None
    if not _permitted(label):
        return f"{name}: {label}"
    return None


def main() -> int:
    """Fail (exit 1) listing every dependency whose license is not allowed."""
    failures: list[str] = []
    checked = 0
    dists = sorted(distributions(), key=lambda d: (d.metadata["Name"] or "").lower())
    for dist in dists:
        name = (dist.metadata["Name"] or "").strip()
        if not name:
            continue
        checked += 1
        failure = _license_failure(name, dist)
        if failure:
            failures.append(failure)
    if checked < MIN_DISTRIBUTIONS:
        failures.append(
            f"only {checked} distributions found — sync all extras before gating"
        )
    if failures:
        print("license gate failures:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print(f"license gate: all {checked} dependency licenses permitted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
