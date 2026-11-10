"""Local server: JSON API + the single-page UI. Standard library only.

    python -m darc2.server                 # http://127.0.0.1:8000
    python -m darc2.server --backend ollama --model qwen2.5:3b

Plugin endpoints for an existing bot (any language, any model):
    POST /api/plugin/observe  {"conversation": id, "text": "..."}   -> tags, kind, asks, context (prompt block)
    POST /api/plugin/guard    {"conversation": id, "draft": "..."}  -> checked reply (or template fallback) + issues
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .backends import HFBackend, OllamaBackend
from .session import DarcSession

ROOT = Path(__file__).resolve().parent.parent
UI = ROOT / "ui"


class App:
    def __init__(self, backend: str = "auto", model: str = "", host: str = "http://localhost:11434",
                 verifier: str = "off", act_model: str = "") -> None:
        self.lock = threading.RLock()
        self.convs: "OrderedDict[str, dict]" = OrderedDict()
        self.cfg = {"backend": "offline", "model": model, "host": host, "status": "", "models": [],
                    "verifier": "off", "verifier_label": "none", "verifier_status": "", "act_model": act_model}
        self._hf = None
        self.verifier = None
        self.configure(backend, model, host)
        self.set_verifier(verifier, act_model)

    # ------------------------------------------------------------ verifier (DeBERTa NLI)
    def set_verifier(self, mode: str, act_model: str = "") -> dict:
        status, ver = "", None
        if mode == "nli":
            try:
                if self.verifier is None or getattr(self.verifier, "_act_model", "") != act_model:
                    from .verifier import NLIVerifier
                    self.verifier = NLIVerifier(act_model=act_model or None)
                    self.verifier._act_model = act_model
                ver = self.verifier
            except Exception as exc:                          # noqa: BLE001
                mode, status = "off", f"Could not load the DeBERTa verifier ({type(exc).__name__}: {exc}). Running with regex cues."
        with self.lock:
            self.cfg.update(verifier=mode, verifier_label=getattr(ver, "name", "none") if ver else "none",
                            verifier_status=status, act_model=act_model)
            for c in self.convs.values():
                if c.get("static"):
                    continue
                c["session"].set_verifier(ver)
            self._active_verifier = ver
        return self.public_cfg()

    # ------------------------------------------------------------ backend selection
    def probe_ollama(self, host: str) -> list:
        try:
            return OllamaBackend(host=host).models()
        except Exception:                                       # noqa: BLE001
            return []

    def configure(self, backend: str, model: str = "", host: str = "") -> dict:
        host = host or self.cfg["host"]
        models = self.probe_ollama(host)
        status = ""
        if backend == "auto":
            if models:
                backend = "ollama"
                model = model or next((m for m in models if "qwen" in m.lower()), models[0])
            else:
                backend, status = "offline", "Ollama not reachable; running offline (state tracking only)."
        llm = None
        if backend == "ollama":
            if not models:
                backend, status = "offline", f"Ollama not reachable at {host}; running offline."
            else:
                model = model or next((m for m in models if "qwen" in m.lower()), models[0])
                llm = OllamaBackend(model=model, host=host)
                llm.name = f"{model} (Ollama)"
        elif backend == "hf":
            try:
                if self._hf is None or getattr(self._hf, "model_name", "") != (model or "Qwen/Qwen2.5-1.5B-Instruct"):
                    self._hf = HFBackend(model or "Qwen/Qwen2.5-1.5B-Instruct")
                    self._hf.model_name = model or "Qwen/Qwen2.5-1.5B-Instruct"
                llm = self._hf
                llm.name = f"{self._hf.model_name} (local)"
            except Exception as exc:                            # noqa: BLE001
                backend, status = "offline", f"Could not load the Hugging Face model: {exc}"
        with self.lock:
            self.cfg.update(backend=backend, model=model, host=host, status=status, models=models)
            self.llm = llm
            for c in self.convs.values():
                if c.get("static"):
                    continue
                c["session"].set_llm(llm, self.label())
        return self.public_cfg()

    def label(self) -> str:
        return getattr(self.llm, "name", "offline") if self.llm else "offline"

    def public_cfg(self) -> dict:
        c = dict(self.cfg)
        c["label"] = self.label()
        c["live"] = self.llm is not None
        return c

    # ------------------------------------------------------------ recorded demos
    def load_saved(self, folder) -> int:
        """Recorded conversations (ui/saved/*.json) are shown as read-only demos: instant, and they work offline."""
        import json as _json
        from pathlib import Path
        n = 0
        for f in sorted(Path(folder).glob("*.json")):
            try:
                data = _json.loads(f.read_text(encoding="utf-8"))
            except Exception:                                   # noqa: BLE001
                continue
            cid = "demo-" + f.stem
            self.convs[cid] = {"id": cid, "title": data.get("title", f.stem), "created": 0, "updated": 0,
                               "static": data, "session": None, "messages": data.get("messages", []), "last_trace": None}
            n += 1
        return n

    # ------------------------------------------------------------ conversations
    def new_conv(self) -> dict:
        with self.lock:
            cid = uuid.uuid4().hex[:8]
            sess = DarcSession(llm=self.llm, label=self.label(), verifier=getattr(self, "_active_verifier", None))
            c = {"id": cid, "title": "New conversation", "created": time.time(), "updated": time.time(),
                 "session": sess, "messages": [], "last_trace": None}
            self.convs[cid] = c
            return c

    def conv(self, cid: str) -> dict:
        c = self.convs.get(cid)
        if not c:
            raise KeyError(cid)
        return c

    def summary(self, c: dict) -> dict:
        if c.get("static"):
            return {"id": c["id"], "title": c["title"], "turns": c["static"]["snapshot"]["turn"], "updated": 0, "recorded": True}
        return {"id": c["id"], "title": c["title"], "turns": c["session"].engine.g.turn, "updated": c["updated"]}

    def detail(self, c: dict) -> dict:
        if c.get("static"):
            return {"id": c["id"], "title": c["title"], "messages": c["messages"], "snapshot": c["static"]["snapshot"],
                    "config": self.public_cfg(), "recorded": True, "note": c["static"].get("note", "")}
        return {"id": c["id"], "title": c["title"], "messages": c["messages"], "snapshot": c["session"].snapshot(),
                "config": self.public_cfg()}

    def turn(self, cid: str, text: str, compare: bool = False) -> dict:
        with self.lock:
            c = self.conv(cid)
            if c.get("static"):
                raise PermissionError("This is a recorded demo (read-only). Click New Conversation to chat live.")
            res = c["session"].turn(text, compare=compare)
            tr = res.trace
            if c["title"] == "New conversation":
                c["title"] = (text.strip()[:38] + ("…" if len(text.strip()) > 38 else "")) or c["title"]
            c["updated"] = time.time()
            um = {"role": "user", "text": text, "turn": tr.turn, "kind": tr.kind, "tags": tr.tags, "asks": tr.asks}
            bm = {"role": "assistant", "text": res.reply, "turn": tr.turn, "source": res.source, "kind": tr.kind,
                  "asks": tr.asks, "check": tr.reply_check, "baseline": res.baseline_reply, "seconds": res.seconds,
                  "llm_calls": res.llm_calls, "notes": res.notes, "prefs_used": tr.prefs_used}
            c["messages"] += [um, bm]
            c["last_trace"] = tr
            return {"user": um, "assistant": bm, "snapshot": c["session"].snapshot(), "title": c["title"]}


def make_handler(app: App):
    demos_path = UI / "demos.json"

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):                       # quiet
            pass

        # ---- helpers
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode())

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return {}

        # ---- routes
        def do_GET(self):
            path = urlparse(self.path).path
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, (UI / "index.html").read_bytes(), "text/html; charset=utf-8")
                if path.startswith("/vendor/"):
                    f = (UI / "vendor" / Path(path).name)
                    if f.is_file():
                        return self._send(200, f.read_bytes(), mimetypes.guess_type(str(f))[0] or "application/octet-stream")
                    return self._json({"error": "not found"}, 404)
                if path == "/api/config":
                    return self._json(app.public_cfg())
                if path == "/api/demos":
                    return self._send(200, demos_path.read_bytes() if demos_path.exists() else b"[]")
                if path == "/api/conversations":
                    with app.lock:
                        return self._json([app.summary(c) for c in reversed(list(app.convs.values()))])
                parts = path.strip("/").split("/")
                if len(parts) == 3 and parts[:2] == ["api", "conversations"]:
                    with app.lock:
                        return self._json(app.detail(app.conv(parts[2])))
            except KeyError:
                return self._json({"error": "unknown conversation"}, 404)
            except Exception as exc:                     # noqa: BLE001
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            path = urlparse(self.path).path
            body = self._body()
            try:
                if path == "/api/config":
                    if "verifier" in body and "backend" not in body:
                        return self._json(app.set_verifier(body.get("verifier", "off"), body.get("act_model", "")))
                    out = app.configure(body.get("backend", "auto"), body.get("model", ""), body.get("host", ""))
                    if "verifier" in body:
                        out = app.set_verifier(body["verifier"], body.get("act_model", ""))
                    return self._json(out)
                if path == "/api/conversations":
                    with app.lock:
                        c = app.new_conv()
                        return self._json(app.detail(c))
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[:2] == ["api", "conversations"] and parts[3] == "turn":
                    text = str(body.get("text", "")).strip()
                    if not text:
                        return self._json({"error": "empty message"}, 400)
                    return self._json(app.turn(parts[2], text, bool(body.get("compare"))))
                if path == "/api/plugin/observe":
                    with app.lock:
                        cid = body.get("conversation") or next((k for k, v in app.convs.items() if not v.get("static")), None) or app.new_conv()["id"]
                        c = app.conv(cid)
                        tr = c["session"].observe(str(body.get("text", "")))
                        c["last_trace"] = tr
                        return self._json({"conversation": cid, "turn": tr.turn, "kind": tr.kind, "tags": tr.tags,
                                           "asks": tr.asks, "context": c["session"].context(tr),
                                           "prefs_used": tr.prefs_used})
                if path == "/api/plugin/guard":
                    with app.lock:
                        c = app.conv(body.get("conversation"))
                        tr = c["last_trace"]
                        if tr is None:
                            return self._json({"error": "call /api/plugin/observe first"}, 400)
                        reply, source, chk = c["session"].guard(tr, str(body.get("draft", "")))
                        tr.reply, tr.reply_source, tr.reply_check = reply, source, chk
                        return self._json({"reply": reply, "source": source, "check": chk})
            except KeyError:
                return self._json({"error": "unknown conversation"}, 404)
            except PermissionError as exc:
                return self._json({"error": str(exc)}, 403)
            except Exception as exc:                     # noqa: BLE001
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
            self._json({"error": "not found"}, 404)

        def do_DELETE(self):
            parts = urlparse(self.path).path.strip("/").split("/")
            if len(parts) == 3 and parts[:2] == ["api", "conversations"]:
                with app.lock:
                    if not parts[2].startswith("demo-"):
                        app.convs.pop(parts[2], None)
                return self._json({"ok": True})
            self._json({"error": "not found"}, 404)

    return H


def serve(host: str = "127.0.0.1", port: int = 8000, backend: str = "auto", model: str = "",
          ollama_host: str = "http://localhost:11434", block: bool = True, verifier: str = "off", act_model: str = ""):
    app = App(backend, model, ollama_host, verifier, act_model)
    app.load_saved(Path(__file__).resolve().parent.parent / "ui" / "saved")
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    srv.daemon_threads = True
    if block:
        cfg = app.public_cfg()
        print(f"DARC  http://{host}:{srv.server_address[1]}   model: {cfg['label']}   verifier: {cfg['verifier_label']}"
              + (f"   ({cfg['status']})" if cfg["status"] else "") + (f"   ({cfg['verifier_status']})" if cfg["verifier_status"] else ""))
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    return srv, app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--backend", default="auto", choices=["auto", "offline", "ollama", "hf"])
    ap.add_argument("--model", default="")
    ap.add_argument("--ollama-host", default="http://localhost:11434")
    ap.add_argument("--verifier", default="off", choices=["off", "nli"], help="nli = DeBERTa-v3 NLI verifier")
    ap.add_argument("--act-model", default="", help="directory of a fine-tuned act head (train/train_acts.py)")
    a = ap.parse_args()
    serve(a.host, a.port, a.backend, a.model, a.ollama_host, True, a.verifier, a.act_model)


if __name__ == "__main__":
    main()
