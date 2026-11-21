"""Cloud entry point. Wraps the local DARC server without changing it.

    python -m deploy.cloud            # reads PORT, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, DARC_LOCKED from the environment

Adds only what a public deployment needs: a hosted model, /health, locked settings, a per-IP rate limit, request size
and conversation caps. The local app (python -m darc2.server) is untouched and never imports this package.
"""
from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path

from darc2 import server as base

from .hosted import OpenAICompatBackend

_local_make_handler = base.make_handler          # the untouched local handler we wrap

LOCKED = os.environ.get("DARC_LOCKED", "1") == "1"                 # locked unless explicitly turned off
MAX_CONVS = int(os.environ.get("DARC_MAX_CONVS", "200"))
MAX_BODY = int(os.environ.get("DARC_MAX_BODY", "8000"))
RATE_PER_MIN = int(os.environ.get("DARC_RATE_PER_MIN", "30"))
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
_hits: dict = {}


def rate_ok(ip: str) -> bool:
    now = time.time()
    q = [t for t in _hits.get(ip, []) if now - t < 60]
    ok = len(q) < RATE_PER_MIN
    if ok:
        q.append(now)
    _hits[ip] = q
    return ok


class CloudApp(base.App):
    def configure(self, backend: str, model: str = "", host: str = "") -> dict:
        if backend != "openai":
            return super().configure(backend, model, host)
        key = os.environ.get("LLM_API_KEY", "")
        if not key:
            out = super().configure("offline", model, host)
            self.cfg["status"] = "LLM_API_KEY is not set; running offline."
            return self.public_cfg()
        model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        url = os.environ.get("LLM_BASE_URL", DEFAULT_URL)
        llm = OpenAICompatBackend(model, url, key)
        llm.name = f"{model} (hosted)"
        with self.lock:
            self.cfg.update(backend="openai", model=model, host=url, status="", models=[model])
            self.llm = llm
            for c in self.convs.values():
                if not c.get("static"):
                    c["session"].set_llm(llm, self.label())
        return self.public_cfg()

    def public_cfg(self) -> dict:
        c = super().public_cfg()
        c["locked"] = LOCKED
        return c

    def new_conv(self) -> dict:
        with self.lock:
            live = [k for k, v in self.convs.items() if not v.get("static")]
            if len(live) >= MAX_CONVS:
                self.convs.pop(live[0], None)                     # drop the oldest live conversation
            return super().new_conv()


_OLD = '$("#model").value=c.live&&c.backend==="ollama"?"ollama:"+c.model:"offline";'
_NEW = ('if(c.backend==="openai"){$("#model").innerHTML=`<option value="openai">${esc(c.model)} (hosted)</option>`}'
        '$("#model").value=c.live&&c.backend==="ollama"?"ollama:"+c.model:c.live&&c.backend==="openai"?"openai":"offline";'
        '$("#model").disabled=$("#ver").disabled=!!c.locked;')


def make_handler(app):
    Base = _local_make_handler(app)
    ui = Path(base.UI)

    class H(Base):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                return self._json({"ok": True})
            if path in ("/", "/index.html"):
                html = (ui / "index.html").read_text(encoding="utf-8").replace(_OLD, _NEW)
                return self._send(200, html.encode(), "text/html; charset=utf-8")
            return super().do_GET()

        def do_POST(self):
            path = self.path.split("?")[0]
            n = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(min(n, MAX_BODY + 1))
            if n > MAX_BODY:
                return self._json({"error": "Message too long."}, 413)
            ip = (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()
            if path == "/api/config" and LOCKED:
                return self._json({"error": "Settings are locked on this deployment."}, 403)
            if path not in ("/api/config", "/api/conversations") and not rate_ok(ip):
                return self._json({"error": "Too many requests. Please wait a minute."}, 429)
            orig, self.rfile = self.rfile, io.BytesIO(data)
            try:
                return super().do_POST()
            finally:
                self.rfile = orig

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--backend", default="openai", choices=["openai", "offline"])
    a = ap.parse_args()
    base.App, base.make_handler = CloudApp, make_handler
    base.serve(a.host, a.port, a.backend, "", "http://localhost:11434", True, "off", "")


if __name__ == "__main__":
    main()
