#!/usr/bin/env bash
set -euo pipefail

# The Python runner provisions and owns every disposable dependency. This
# wrapper intentionally contains no endpoint or cleanup shortcuts.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec uv run python "$ROOT_DIR/scripts/r5_04_e2e_runner.py" "$@"
