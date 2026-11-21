#!/usr/bin/env bash
set -euo pipefail

# This runner assumes the caller has already started disposable Neo4j and
# Redis containers. It refuses the repository's ordinary shared ports.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEO4J_URI="${R5_E2E_NEO4J_URI:-bolt://127.0.0.1:17687}"
NEO4J_USERNAME="${R5_E2E_NEO4J_USERNAME:-neo4j}"
NEO4J_PASSWORD="${R5_E2E_NEO4J_PASSWORD:?Set R5_E2E_NEO4J_PASSWORD to the disposable Neo4j password}"
REDIS_URL="${R5_E2E_REDIS_URL:-redis://127.0.0.1:16379/0}"
API_URL="${R5_E2E_API_URL:-http://127.0.0.1:18000}"
FRONTEND_URL="${R5_E2E_FRONTEND_URL:-http://127.0.0.1:13000}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/medtext2kg-uv-cache}"

case "$NEO4J_URI $REDIS_URL $API_URL $FRONTEND_URL" in
  *":7687"*|*":6379"*|*":8000"*|*":3000"*)
    echo "refusing ordinary/shared ports; use disposable R5_E2E_* addresses" >&2
    exit 2
    ;;
esac
for endpoint in "$NEO4J_URI" "$REDIS_URL" "$API_URL" "$FRONTEND_URL"; do
  case "$endpoint" in
    *127.0.0.1*|*localhost*) ;;
    *) echo "refusing non-local E2E endpoint: $endpoint" >&2; exit 2 ;;
  esac
done

export NEO4J_URI NEO4J_USERNAME NEO4J_PASSWORD REDIS_URL DEMO_MODE=true PYTHONPATH="$ROOT_DIR/src" UV_CACHE_DIR

cd "$ROOT_DIR"
uv run python scripts/bootstrap_neo4j_schema.py --apply --json

api_pid=""
frontend_pid=""
cleanup() {
  [[ -n "$frontend_pid" ]] && kill "$frontend_pid" 2>/dev/null || true
  [[ -n "$api_pid" ]] && kill "$api_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

api_port="${API_URL##*:}"
frontend_port="${FRONTEND_URL##*:}"
uv run uvicorn medtext2kg.api.main:app --host 127.0.0.1 --port "$api_port" &
api_pid=$!

BACKEND_API_URL="$API_URL" npm --prefix frontend run build >/tmp/medtext2kg-r5-frontend-build.log
BACKEND_API_URL="$API_URL" npm --prefix frontend run start -- --hostname 127.0.0.1 -p "$frontend_port" &
frontend_pid=$!

for _ in $(seq 1 60); do
  curl --fail --silent "$API_URL/health/live" >/dev/null && break
  sleep 1
done
curl --fail --silent "$API_URL/health/ready" >/dev/null

export PLAYWRIGHT_API_URL="$API_URL"
export PLAYWRIGHT_BASE_URL="$FRONTEND_URL"
export PLAYWRIGHT_REUSE_EXISTING_SERVER=true
export PLAYWRIGHT_COMMIT_SHA="$(git rev-parse HEAD)"
npx --prefix frontend playwright test -c "$ROOT_DIR/tests/e2e/playwright.config.js"
