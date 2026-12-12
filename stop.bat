@echo off
chcp 65001 >nul
rem 전력품질 이벤트 분석 서비스 — 끄기 (화면 8501, API 8000 포트를 쓰는 프로세스를 끝낸다)
powershell -NoProfile -Command "$n=0; foreach ($p in 8501, 8000) { Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue; $n++ } }; if ($n) { '  서버를 껐습니다.' } else { '  켜져 있는 서버가 없습니다.' }"
exit /b 0
