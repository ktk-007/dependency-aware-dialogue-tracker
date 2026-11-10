@echo off
cd /d "%~dp0"
echo Starting DARC. Open http://127.0.0.1:8000 in your browser.
where ollama >/dev/null 2>/dev/null && (echo Ollama found: using model qwen2.5:3b & python -m darc2.server --backend ollama --model qwen2.5:3b) || (echo Ollama not found: running offline, state tracking only & python -m darc2.server --backend offline)
pause
