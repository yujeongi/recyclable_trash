#!/usr/bin/env bash
set -Eeuo pipefail

DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DEMO_DIR"

docker compose -f docker-compose.yml stop
echo "[OK] FINAL_DEMO를 정지했습니다."
