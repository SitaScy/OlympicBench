#!/usr/bin/env bash
set -euo pipefail
test "$(id -u)" = 0
mkdir -p /logs/verifier
chmod go-w /logs /app
chmod 700 /logs/verifier /tests
if [[ -f /app/policy.py && ! -L /app/policy.py ]]; then
    chmod 644 /app/policy.py
fi
python3 -I -B -u /tests/grade.py
