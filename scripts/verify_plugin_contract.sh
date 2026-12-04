#!/usr/bin/env bash
# Runs the plugin contract checks that .github/workflows/plugin-contract.yml runs in CI:
# the backend custom-module tests, the frontend plugin contract tests (Vitest + jsdom), and the
# Studio build. CPU only. Per AGENTS.md, run it on a cloud pod, not on the maintainer's machine.
#
#   scripts/verify_plugin_contract.sh            # backend + frontend
#   scripts/verify_plugin_contract.sh backend    # backend only
#   scripts/verify_plugin_contract.sh frontend   # frontend only
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHAT="${1:-all}"

run_backend() {
  echo "== backend: tests/test_custom_modules_*.py"
  cd "$ROOT/backend"
  local py=".venv/bin/python"
  [[ -x "$py" ]] || py="python3"
  "$py" -m pytest -v tests/test_custom_modules_*.py
}

run_frontend() {
  echo "== frontend: npm ci, audit, plugin contract tests, build"
  cd "$ROOT/frontend"
  npm ci --ignore-scripts
  npm audit --audit-level=high --omit=dev
  npm test
  npm run build
}

case "$WHAT" in
  backend) run_backend ;;
  frontend) run_frontend ;;
  all) run_backend; run_frontend ;;
  *) echo "usage: $0 [all|backend|frontend]" >&2; exit 2 ;;
esac
