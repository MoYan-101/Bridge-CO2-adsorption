#!/usr/bin/env bash
set -euo pipefail

BRIDGE_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BRIDGE_REPO_ROOT"

python scripts/check_python_version.py
python scripts/verify_reference_results.py
