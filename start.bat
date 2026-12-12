@echo off
chcp 65001 >nul
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title 전력품질 이벤트 분석 서비스
set "PYTHONIOENCODING=utf-8"
set "PY=.venv\Scripts\python.exe"
set "UI_PORT=8501"
set "API_PORT=8000"

echo.
echo  ==================================================
echo    전력품질 이벤트 분석 서비스 — 실행
echo  ==================================================
echo.

rem ── 이미 켜져 있으면 브라우저만 연다 ──────────────────────────
curl -s -o nul http://localhost:%UI_PORT%/_stcore/health && (
    echo  이미 실행 중입니다. 브라우저를 엽니다.
    if not defined PQ_NONINTERACTIVE start "" http://localhost:%UI_PORT%
    goto :end
)

rem ── 1. Python 확인 ────────────────────────────────────────────
if not exist "%PY%" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo  [오류] Python 을 찾지 못했습니다.
        echo         Python 3.10 이상을 설치하고 "Add python.exe to PATH" 를 체크한 뒤 다시 실행하세요.
        echo         https://www.python.org/downloads/
        goto :fail
    )
    echo  [1/4] 가상환경을 만드는 중입니다 ^(처음 한 번^)...
    python -m venv .venv
    if errorlevel 1 goto :fail
) else (
    echo  [1/4] 가상환경 확인
)

rem ── 2. 패키지 ────────────────────────────────────────────────
"%PY%" -c "import fastapi, streamlit, sklearn, comtrade, pydantic" >nul 2>nul
if errorlevel 1 (
    echo  [2/4] 패키지를 설치하는 중입니다 ^(처음 한 번, 몇 분 걸립니다^)...
    "%PY%" -m pip install --upgrade pip -q
    "%PY%" -m pip install -r requirements.txt -q
    if errorlevel 1 goto :fail
) else (
    echo  [2/4] 패키지 확인
)

rem ── 3. 기준 파일 검증 + 모델 ──────────────────────────────────
echo  [3/4] 기준 파일 검증
"%PY%" scripts\validate_config.py
if errorlevel 1 (
    echo  [오류] 기준 파일에 틀린 곳이 있습니다. 위 메시지의 줄을 고친 뒤 다시 실행하세요.
    goto :fail
)
if not exist "models\metadata.json" (
    echo        판정 모델을 학습하는 중입니다 ^(처음 한 번, 약 20초^)...
    "%PY%" scripts\train.py --no-validate
    if errorlevel 1 goto :fail
)

rem ── 4. 서버 시작 ──────────────────────────────────────────────
echo  [4/4] 서버를 시작합니다
if not exist logs mkdir logs
start "PQ API" /min cmd /c ""%PY%" -m uvicorn pqsvc.api:app --host 127.0.0.1 --port %API_PORT% > logs\api.log 2>&1"
start "PQ UI" /min cmd /c ""%PY%" -m streamlit run app.py --server.port %UI_PORT% > logs\ui.log 2>&1"

set /a n=0
:wait
ping -n 2 127.0.0.1 >nul
set /a n+=1
curl -s -o nul http://localhost:%UI_PORT%/_stcore/health && curl -s -o nul http://localhost:%API_PORT%/health && goto :ready
if !n! lss 90 goto :wait
echo  [오류] 90초 안에 서버가 뜨지 않았습니다. logs\api.log, logs\ui.log 를 확인하세요.
goto :fail

:ready
echo.
echo  --------------------------------------------------
echo    화면      http://localhost:%UI_PORT%      ^(⑤ 파일 분석, ⑥ 기준·조치 관리^)
echo    API 문서  http://localhost:%API_PORT%/docs
echo  --------------------------------------------------
echo.
if defined PQ_NONINTERACTIVE goto :end
start "" http://localhost:%UI_PORT%
echo  끄려면 이 창에서 아무 키나 누르세요 ^(또는 stop.bat 실행^).
pause >nul
call "%~dp0stop.bat"
goto :end

:fail
echo.
echo  실행하지 못했습니다. 위 메시지를 확인하세요.
if not defined PQ_NONINTERACTIVE pause
endlocal
exit /b 1

:end
endlocal
exit /b 0
