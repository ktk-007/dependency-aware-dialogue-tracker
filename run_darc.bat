@echo off
cd /d "%~dp0"
set "OLL=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLL%" set "OLL=ollama"
start "" "http://127.0.0.1:8000"
"%OLL%" list >nul 2>nul
if %errorlevel%==0 (
  echo Ollama found. Making sure the model is downloaded...
  "%OLL%" pull qwen2.5:7b
  python -m darc2.server --backend ollama --model qwen2.5:7b --verifier nli
) else (
  echo Ollama is not installed or not running, so this runs without a chat model.
  echo Install Ollama from ollama.com once, then run this file again.
  python -m darc2.server --backend offline
)
pause
