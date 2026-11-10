"""Record a conversation against a running DARC server and save it as a ready-to-show demo.
Usage: python -m eval.record_demo <name> "<title>" <lines.json | laptop> [--port 8000] [--note "text"]
Writes ui/saved/<name>.json; the server lists these at startup under 'Recorded demos'."""
import json, sys, time, urllib.request as u
from pathlib import Path
from eval.live_conv import DEFAULT, post


def get(port, path):
    return json.load(u.urlopen(f"http://127.0.0.1:{port}{path}", timeout=60))


def main():
    a = sys.argv[1:]
    port, note = 8000, ""
    if "--port" in a:
        i = a.index("--port"); port = int(a[i + 1]); del a[i:i + 2]
    if "--note" in a:
        i = a.index("--note"); note = a[i + 1]; del a[i:i + 2]
    name, title, src = a[0], a[1], a[2]
    lines = DEFAULT if src == "laptop" else json.load(open(src))
    c = post(port, "/api/conversations", {})
    for t in lines:
        t0 = time.time()
        r = post(port, f"/api/conversations/{c['id']}/turn", {"text": t})
        print(f"{time.time()-t0:4.0f}s  {t[:70]}  -> {r['assistant']['source']}", flush=True)
    d = get(port, f"/api/conversations/{c['id']}")
    out = {"title": title, "note": note, "messages": d["messages"], "snapshot": d["snapshot"]}
    dest = Path(__file__).resolve().parent.parent / "ui" / "saved" / f"{name}.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("saved", dest, len(out["messages"]), "messages")


if __name__ == "__main__":
    main()
