#!/usr/bin/env bash
# Regenerate the exact versions the Docker image, the install scripts and CI install (Python 3.12, every platform).
#   scripts/lock_deps.sh            keep the locked versions that still satisfy pyproject.toml
#   scripts/lock_deps.sh --upgrade  move every package to its newest allowed version
# Run the tests after an upgrade; the weekly "Dependency update" workflow does both.
set -euo pipefail
cd "$(dirname "$0")/../backend"
UPGRADE=()
[[ "${1:-}" == "--upgrade" ]] && UPGRADE=(--upgrade)
TARGET=(--universal --python-version 3.12 --no-header -q)
uv pip compile pyproject.toml --extra dev "${TARGET[@]}" "${UPGRADE[@]}" -o requirements.lock
uv pip compile requirements-gpu.in -c requirements.lock "${TARGET[@]}" "${UPGRADE[@]}" \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match -o requirements-gpu.lock
echo "Locked: $(grep -c '==' requirements.lock) base and $(grep -c '==' requirements-gpu.lock) GPU packages."
