#!/bin/sh
# Container entry point.
#   api       wait for the database, apply migrations, serve the FastAPI app on :8000
#   frontend  serve the Streamlit dashboard on :8501 (talks to the API only)
#   anything else is run as a command, e.g. `python -m backend.ingestion.pipeline all`
set -e

wait_for_db() {
  python - <<'PY'
import sys, time
from sqlalchemy import create_engine, text
from backend.config import get_settings

url = get_settings().database_url.get_secret_value()
for attempt in range(60):
    try:
        with create_engine(url).connect() as conn:
            conn.execute(text("SELECT 1"))
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        print(f"waiting for the database ({exc.__class__.__name__})", flush=True)
        time.sleep(2)
sys.exit("database not reachable after 120 s")
PY
}

case "$1" in
  api)
    wait_for_db
    alembic upgrade head
    exec uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers "${API_WORKERS:-1}"
    ;;
  frontend)
    exec streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
    ;;
  *)
    exec "$@"
    ;;
esac
