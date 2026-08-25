#!/usr/bin/env bash
set -u

DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DEMO_DIR"

fail=0

pass() { echo "[PASS] $1"; }
fail() { echo "[FAIL] $1"; fail=$((fail + 1)); }
check_file() { [[ -f "$1" ]] && pass "$1" || fail "$1"; }

required_files=(
  Dockerfile
  docker-compose.yml
  requirements.txt
  README_KO.md
  "실행 방법.md"
  final_waste_sorter_v16.py
  web_waste_sorter_v16.py
  run_v12_final_camera.py
  run_aihub_waste_tensorrt.py
  recycle_both_union.py
  can_vinyl.py
  final_waste_sorter_v15_config.json
  class_map_ko.json
  export_manifest.json
  engines/general_trash4_v23_fp16.engine
  engines/recycle_fp16.engine
  engines/trash_fp16.engine
  engines/multihead_fp16.engine
  web_v16/index.html
  web_v16/app.js
  web_v16/style.css
)

for file in "${required_files[@]}"; do
  check_file "$file"
done

python3 -c '
from pathlib import Path
files = (
    "final_waste_sorter_v16.py",
    "web_waste_sorter_v16.py",
    "run_v12_final_camera.py",
    "run_aihub_waste_tensorrt.py",
    "recycle_both_union.py",
    "can_vinyl.py",
)
for name in files:
    source = Path(name).read_text(encoding="utf-8")
    compile(source, name, "exec")
' 2>/dev/null && pass "Python 문법" || fail "Python 문법"

bash -n start_demo.sh stop_demo.sh check_demo.sh \
  && pass "Shell 문법" || fail "Shell 문법"

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  pass "Docker 접근"
  docker compose -f docker-compose.yml config >/dev/null 2>&1 \
    && pass "Docker Compose 설정" || fail "Docker Compose 설정"
else
  fail "Docker 접근"
fi

[[ -e /dev/video0 ]] && pass "/dev/video0 카메라" || fail "/dev/video0 카메라"

grep -q 'REMOVE LABEL' final_waste_sorter_v16.py web_v16/app.js \
  && grep -q 'LABEL REMOVED' final_waste_sorter_v16.py web_v16/app.js \
  && pass "최종 PET 라벨 UI" || fail "최종 PET 라벨 UI"

if [[ -f SHA256SUMS.txt ]]; then
  sha256sum --check --quiet SHA256SUMS.txt \
    && pass "파일 무결성" || fail "파일 무결성"
fi

exit "$fail"
