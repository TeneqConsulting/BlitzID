"""Alembic environment behavior."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

WEB_ROOT = Path(__file__).resolve().parents[1]

_INI = """
[alembic]
script_location = migrations

[loggers]
keys = root

[handlers]
keys = console

[formatters]
keys = generic

[logger_root]
level = WARN
handlers = console

[handler_console]
class = StreamHandler
args = (sys.stderr,)
level = NOTSET
formatter = generic

[formatter_generic]
format = %(levelname)-5.5s [%(name)s] %(message)s
"""


def _run_alembic(
    ini_path: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "alembic", "-c", str(ini_path), "upgrade", "head"],
        capture_output=True,
        text=True,
        cwd=WEB_ROOT,
        env=env,
        timeout=120,
    )


def test_upgrade_requires_a_database_url(tmp_path: Path) -> None:
    ini_path = tmp_path / "alembic-test.ini"
    ini_path.write_text(_INI)
    env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    env["PYTHONPATH"] = str(WEB_ROOT)
    result = _run_alembic(ini_path, env)
    assert result.returncode != 0
    assert "DATABASE_URL is not set" in result.stderr


def test_upgrade_uses_the_environment_database_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ini_path = tmp_path / "alembic-test.ini"
    ini_path.write_text(_INI)
    url = f"sqlite+pysqlite:///{tmp_path / 'migrations.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    result = _run_alembic(ini_path, dict(os.environ))
    assert result.returncode == 0, result.stderr
