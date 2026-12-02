from fastapi.testclient import TestClient

from backend.main import app
from tests.conftest import requires_db


@requires_db
def test_health_reports_database_and_revision(migrated_db):
    with TestClient(app) as client:
        r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["schema_revision"]
    assert body["llm_provider"] == "none"


def test_openapi_docs_available():
    with TestClient(app) as client:
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200
