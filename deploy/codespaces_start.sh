#!/usr/bin/env bash
# Starts the cloud version of DARC inside a GitHub Codespace and makes port 8000 public.
# LLM_API_KEY comes from a Codespaces secret (github.com/settings/codespaces), never from the repo.
cd "$(dirname "$0")/.." || exit 1

# Pick a current Flash model from the provider unless LLM_MODEL is set (Gemini model names change often).
if [ -n "$LLM_API_KEY" ] && [ -z "$LLM_MODEL" ]; then
  LLM_MODEL=$(curl -fs -H "Authorization: Bearer $LLM_API_KEY" "${LLM_BASE_URL%/}/models" | python -c '
import json, re, sys
ids = [m["id"].removeprefix("models/") for m in json.load(sys.stdin).get("data", [])]
bad = ("lite", "image", "tts", "audio", "live", "embed", "preview", "exp", "omni", "robotics")
ok = sorted((i for i in ids if re.fullmatch(r"gemini-[0-9.]+-flash", i) and not any(b in i for b in bad)),
           key=lambda i: [int(x) for x in i.split("-")[1].split(".")], reverse=True)
print(ok[0] if ok else "")' 2>/dev/null)
  export LLM_MODEL
  echo "Using model: ${LLM_MODEL:-none found (check the key)}"
fi

pkill -f "python -m deploy.cloud" 2>/dev/null || true
nohup python -m deploy.cloud --port 8000 > /tmp/darc.log 2>&1 &

for _ in $(seq 1 20); do
  curl -fs http://localhost:8000/health >/dev/null 2>&1 && break
  sleep 1
done

if [ -n "$CODESPACE_NAME" ]; then
  gh codespace ports visibility 8000:public -c "$CODESPACE_NAME" >/dev/null 2>&1 \
    || echo "Could not make the port public automatically: Ports tab -> right-click 8000 -> Port Visibility -> Public"
  echo "DARC public link: https://${CODESPACE_NAME}-8000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN}"
fi
[ -z "$LLM_API_KEY" ] && echo "LLM_API_KEY is not set: recorded demos work, live chat is offline."
echo "Server log: tail -f /tmp/darc.log"
