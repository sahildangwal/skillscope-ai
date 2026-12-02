"""Container health check: exit 0 if the URL answers with HTTP 2xx. Usage: healthcheck.py URL"""

import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=4) as r:
        sys.exit(0 if 200 <= r.status < 300 else 1)
except Exception:  # noqa: BLE001
    sys.exit(1)
