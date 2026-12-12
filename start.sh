#!/usr/bin/env bash
# 전력품질 이벤트 분석 서비스 — 실행 (Linux·macOS)
#   ./start.sh        처음이면 가상환경·패키지·모델을 준비하고 화면·API 를 띄운다. Ctrl+C 로 끈다.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
UI_PORT=8501; API_PORT=8000
PY=.venv/bin/python

if [ ! -x "$PY" ]; then
  command -v python3 >/dev/null || { echo "[오류] python3 가 필요합니다 (3.10 이상)"; exit 1; }
  echo "[1/4] 가상환경을 만드는 중입니다 (처음 한 번)..."
  python3 -m venv .venv
fi
if ! "$PY" -c "import fastapi, streamlit, sklearn, comtrade, pydantic" 2>/dev/null; then
  echo "[2/4] 패키지를 설치하는 중입니다 (처음 한 번, 몇 분 걸립니다)..."
  "$PY" -m pip install --upgrade pip -q
  "$PY" -m pip install -r requirements.txt -q
fi
echo "[3/4] 기준 파일 검증"
"$PY" scripts/validate_config.py
if [ ! -f models/metadata.json ]; then
  echo "      판정 모델을 학습하는 중입니다 (처음 한 번, 약 20초)..."
  "$PY" scripts/train.py --no-validate
fi

echo "[4/4] 서버를 시작합니다"
mkdir -p logs
"$PY" -m uvicorn pqsvc.api:app --host 127.0.0.1 --port "$API_PORT" > logs/api.log 2>&1 &
API_PID=$!
"$PY" -m streamlit run app.py --server.port "$UI_PORT" > logs/ui.log 2>&1 &
UI_PID=$!
trap 'echo; echo "서버를 끕니다."; kill $API_PID $UI_PID 2>/dev/null' EXIT INT TERM

for _ in $(seq 1 90); do
  if curl -s -o /dev/null "http://localhost:$UI_PORT/_stcore/health" && curl -s -o /dev/null "http://localhost:$API_PORT/health"; then
    echo
    echo "  화면      http://localhost:$UI_PORT   (⑤ 파일 분석, ⑥ 기준·조치 관리)"
    echo "  API 문서  http://localhost:$API_PORT/docs"
    echo "  끄려면 Ctrl+C"
    (command -v xdg-open >/dev/null && xdg-open "http://localhost:$UI_PORT" || command -v open >/dev/null && open "http://localhost:$UI_PORT") >/dev/null 2>&1 || true
    wait
    exit 0
  fi
  sleep 1
done
echo "[오류] 90초 안에 서버가 뜨지 않았습니다. logs/api.log, logs/ui.log 를 확인하세요."
exit 1
