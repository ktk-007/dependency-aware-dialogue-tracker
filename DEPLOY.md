# Deploying DARC (free, public link)

The local app (`python -m darc2.server`, Ollama + Qwen + DeBERTa) is unchanged and never imports `deploy/`.
The cloud version is a thin wrapper in `deploy/` that adds only what a public site needs:
a hosted model, `/health`, locked settings, a per-IP rate limit, and request/conversation caps.

## 1. Get a free LLM key
Google AI Studio (https://aistudio.google.com) gives a free Gemini key. Any OpenAI-compatible provider works:
set `LLM_BASE_URL` and `LLM_MODEL` to match. Model names change, so list them first:
    GET <LLM_BASE_URL>/models   (header: Authorization: Bearer <key>)
Free-tier prompts may be used by the provider for training: do not type anything private on the demo.

## 2. Deploy on Render
1. Push this repo to GitHub.
2. render.com -> New -> Blueprint -> pick the repo (it reads `render.yaml`).
3. When asked, paste `LLM_API_KEY`. Click Apply.
4. Your link is `https://darc-xxxx.onrender.com`.

The free tier sleeps after ~15 min idle: open the link a few minutes before presenting.
Recorded demos work even with no key. Live chats are in memory and reset on restart.

## Settings (environment variables)
| Name | Meaning |
|---|---|
| `LLM_API_KEY` | hosted model key (required for live chat) |
| `LLM_BASE_URL`, `LLM_MODEL` | provider endpoint and model |
| `DARC_LOCKED` | `1` (default): visitors cannot change backend/verifier |
| `DARC_RATE_PER_MIN` | per-IP requests per minute (default 30) |
| `DARC_MAX_CONVS`, `DARC_MAX_BODY` | caps on live conversations and request size |

## Try the cloud version on your laptop
    set PORT=8000
    set LLM_API_KEY=your-key
    python -m deploy.cloud

## Backup for the presentation (real local setup, no cloud)
    python -m darc2.server --backend ollama --model qwen2.5:7b --verifier nli
    cloudflared tunnel --url http://localhost:8000

## Deploy on GitHub Codespaces (used for the presentation link)
1. Add the key once: github.com/settings/codespaces -> Secrets -> New secret
   Name `LLM_API_KEY`, value your key, Repository access: `ktk-007/dependency-aware-dialogue-tracker`.
2. Set the idle timeout: same page -> Default idle timeout -> 240 minutes.
3. Push the repo. On GitHub: Code -> Codespaces -> Create codespace on main.
4. Wait for setup to finish. The terminal prints `DARC public link: https://...-8000.app.github.dev`.
   If it says the port could not be made public: Ports tab -> right-click 8000 -> Port Visibility -> Public.
5. After the presentation: stop the codespace (github.com/codespaces -> ... -> Stop) so it stops using free hours.

The link only works while the codespace is running. Start it about 10 minutes before you present.
Restart the server by hand: `bash deploy/codespaces_start.sh`. Log: `tail -f /tmp/darc.log`.
