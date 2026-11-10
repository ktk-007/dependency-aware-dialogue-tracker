"""Replay a conversation against a running DARC server and print what was understood on each turn.
Usage: python -m eval.live_conv [conversation.json] [--port 8000]   (default: the built-in laptop conversation)"""
import json, sys, time, urllib.request as u

DEFAULT = ["i want to buy a laptop suggest me some",
           "actually my budget is 120,000 and im looking for college purposes ml,dl projects and a light gaming",
           "i want one with a dedicated graphics card",
           "how about dell xps 15",
           "i want to buy dell xps 15 for 200,000",
           "and i prefer buying azus rog the flagship one zephyrus for 300,00"]


def post(port, path, body):
    r = u.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(u.urlopen(r, timeout=900))


def main():
    port = 8000
    args = [a for a in sys.argv[1:]]
    if "--port" in args:
        i = args.index("--port"); port = int(args[i + 1]); del args[i:i + 2]
    lines = json.load(open(args[0])) if args else DEFAULT
    c = post(port, "/api/conversations", {})
    for t in lines:
        t0 = time.time()
        r = post(port, f"/api/conversations/{c['id']}/turn", {"text": t})
        a, sn = r["assistant"], r["snapshot"]
        tr = sn["traces"][-1]
        print(f"\nUSER: {t}  ({time.time()-t0:.0f}s)")
        print("  RAW :", (tr["raw_output"] or "")[:500].replace("\n", " "))
        print("  BOT :", a["text"][:220].replace("\n", " "), f"[{a['source']}]")
        if a.get("check") and not a["check"]["ok"]:
            print("  CHECK FAILED:", a["check"]["issues"])
        print("  TAGS:", [(x["type"], x["label"]) for x in r["user"]["tags"]], "| asks:", [k["text"][:70] for k in a.get("asks", [])])
    print("\nNODES:", [(n["id"], n["kind"], n["label"], n["status"]) for n in sn["nodes"]])
    print("PREFS:", [(p["polarity"], p["value"], p["status"]) for p in sn["preferences"]])


if __name__ == "__main__":
    main()
