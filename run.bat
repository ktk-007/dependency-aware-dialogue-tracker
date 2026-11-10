@echo off
cd /d "%~dp0"
title DARC server
echo Starting DARC at http://127.0.0.1:8000  (close this window or press Ctrl+C to stop)
echo The first reply takes about a minute while the models load.
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
python -m darc2.server --backend ollama --model qwen2.5:7b --verifier nli
pause