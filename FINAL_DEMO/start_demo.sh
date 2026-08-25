#!/usr/bin/env bash
set -Eeuo pipefail

DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$DEMO_DIR"

COMPOSE_FILE="docker-compose.yml"
DEMO_CONTAINER="final-demo-waste-sorter"
RELATED_CONTAINERS=(
  "final-demo-waste-sorter"
  "final-waste-sorter-web"
  "v16-waste-sorter-web"
  "v16dp-waste-sorter-web"
)
STOPPED_CONTAINERS=()

restore_previous() {
  local exit_code=$?
  trap - EXIT
  if (( exit_code != 0 )); then
    echo "[ERROR] FINAL_DEMO 실행 실패. 이번 실행에서 정지한 기존 서비스를 복구합니다." >&2
    docker compose -f "$COMPOSE_FILE" stop >/dev/null 2>&1 || true
    local container
    for container in "${STOPPED_CONTAINERS[@]}"; do
      docker start "$container" >/dev/null 2>&1 || true
    done
  fi
  exit "$exit_code"
}
trap restore_previous EXIT

command -v docker >/dev/null 2>&1 || {
  echo "[ERROR] Docker가 설치되어 있지 않습니다." >&2
  exit 1
}
docker info >/dev/null 2>&1 || {
  echo "[ERROR] Docker daemon에 접근할 수 없습니다." >&2
  exit 1
}
[[ -e /dev/video0 ]] || {
  echo "[ERROR] /dev/video0 카메라를 찾을 수 없습니다." >&2
  exit 1
}

echo "[FINAL_DEMO] Docker 이미지를 빌드합니다..."
docker compose -f "$COMPOSE_FILE" build

for container in "${RELATED_CONTAINERS[@]}"; do
  if docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null | grep -qx true; then
    echo "[FINAL_DEMO] 카메라와 8088 포트를 위해 관련 컨테이너를 정지합니다: $container"
    docker stop "$container" >/dev/null
    STOPPED_CONTAINERS+=("$container")
  fi
done

if command -v ss >/dev/null 2>&1 && ss -H -ltn 'sport = :8088' | grep -q .; then
  echo "[ERROR] 관리 대상이 아닌 프로세스가 8088 포트를 사용 중입니다." >&2
  echo "[INFO] 확인: ss -ltnp 'sport = :8088'" >&2
  exit 1
fi

if command -v fuser >/dev/null 2>&1 && fuser -s /dev/video0; then
  echo "[ERROR] 관리 대상이 아닌 프로세스가 /dev/video0을 사용 중입니다." >&2
  fuser -v /dev/video0 >&2 || true
  exit 1
fi

echo "[FINAL_DEMO] 웹 데모를 시작합니다..."
docker compose -f "$COMPOSE_FILE" up -d --no-build

echo "[FINAL_DEMO] 상태 확인 중..."
for _ in $(seq 1 60); do
  state="$(docker inspect -f '{{.State.Health.Status}}' "$DEMO_CONTAINER" 2>/dev/null || true)"
  if [[ "$state" == "healthy" ]]; then
    echo "[OK] FINAL_DEMO가 정상 실행 중입니다: http://127.0.0.1:8088"
    demo_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    [[ -n "$demo_ip" ]] && echo "[OPEN] http://$demo_ip:8088"
    trap - EXIT
    exit 0
  fi
  if [[ "$state" == "unhealthy" ]]; then
    echo "[ERROR] 컨테이너 health check가 실패했습니다." >&2
    docker compose -f "$COMPOSE_FILE" logs --tail=100
    exit 1
  fi
  sleep 1
done

echo "[ERROR] 60초 안에 준비되지 않았습니다." >&2
docker compose -f "$COMPOSE_FILE" ps
exit 1
