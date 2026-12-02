"""Docker configuration (Phase 14): static checks that need no Docker daemon."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_compose_requires_passwords_and_wires_services():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services) == {"db", "api", "frontend"}
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    # No default password: Compose must refuse to start without one.
    assert "${POSTGRES_PASSWORD:?" in text and "${SKILLSCOPE_READONLY_PASSWORD:?" in text
    assert services["api"]["command"] == ["api"] and services["frontend"]["command"] == ["frontend"]
    assert services["frontend"]["environment"]["SKILLSCOPE_API_URL"] == "http://api:8000"
    assert services["api"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert services["frontend"]["depends_on"]["api"]["condition"] == "service_healthy"
    for name in ("api", "frontend"):
        assert "healthcheck.py" in " ".join(services[name]["healthcheck"]["test"])


def test_image_excludes_secrets_and_data_and_runs_unprivileged():
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for pattern in (".env", "data/", ".git", ".venv"):
        assert pattern in ignore
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER app" in dockerfile
    assert "download.pytorch.org/whl/cpu" in dockerfile  # CPU-only torch
    assert "HF_HUB_OFFLINE" in dockerfile
    assert "API_KEY" not in dockerfile and "PASSWORD" not in dockerfile


def test_entrypoint_and_init_script_exist_and_are_executable():
    for rel in ("docker/entrypoint.sh", "docker/postgres/init-roles.sh"):
        path = ROOT / rel
        assert path.exists() and path.stat().st_mode & 0o111, rel
    assert "alembic upgrade head" in (ROOT / "docker/entrypoint.sh").read_text(encoding="utf-8")
