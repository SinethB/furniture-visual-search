#!/usr/bin/env bash
# Start the API, wait until it is healthy, then run the UI in the foreground.
set -euo pipefail
uvicorn service.api:app --host 0.0.0.0 --port "${API_PORT:-8000}" &
API_PID=$!
for _ in $(seq 1 120); do
  python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:${API_PORT:-8000}/health')" 2>/dev/null && break
  kill -0 "$API_PID" 2>/dev/null || { echo "API failed to start"; exit 1; }
  sleep 1
done
exec python -m service.ui
