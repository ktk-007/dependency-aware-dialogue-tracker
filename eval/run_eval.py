"""Held-out evaluation:  python -m eval.run_eval [--n 40] [--seed 7] [--backend offline|hf|ollama]

Systems
  DARC (noisy ops -> engine)   : tests parser + engine under LLM-style output noise (aliases, string numbers,
                                 prose/fence wrappers, junk ops, redundant re-adds). Extraction is NOT in the loop.
  DARC (text -> backend -> engine): end to end with the chosen language backend.
  Flat KV / Append-only log    : baselines fed the clean gold operations (i.e. they get perfect extraction).

Read this honestly: baselines score 0 on checks they have no mechanism for. The comparison shows capability
gaps in state management, not a win in language understanding. The offline backend was written against the same
sentence shapes, so its text score says nothing about open-ended NLU; use --backend hf/ollama for that.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from darc2.backends import HeuristicBackend
from eval.scenarios import AppendLog, DarcSystem, FAMILIES, FlatKV, run_scenario


def make_backend(kind: str):
    if kind == "offline":
        return HeuristicBackend()
    if kind == "hf":
        from darc2.backends import HFBackend
        return HFBackend()
    if kind == "ollama":
        from darc2.backends import OllamaBackend
        return OllamaBackend()
    raise SystemExit(f"unknown backend {kind}")


def main(argv=None) -> dict:
    try:                                   # the report uses arrows; Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                      # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="scenarios per family")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--backend", default="offline")
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    a = ap.parse_args(argv)

    systems = [("darc_gold", lambda r: DarcSystem("gold", rng=r)),
               ("darc_text", lambda r: DarcSystem("text", backend=make_backend(a.backend), rng=r)),
               ("flat_kv", lambda r: FlatKV()), ("append_log", lambda r: AppendLog())]
    if a.skip_text:
        systems.pop(1)
    # results[system][family][check] -> [passes, total]
    res = {s: defaultdict(lambda: defaultdict(lambda: [0, 0])) for s, _ in systems}
    names = {}
    for fam in FAMILIES:
        for i in range(a.n):
            seed = a.seed * 100003 + i
            for sname, mk in systems:
                rng = random.Random(seed)
                sc = fam(rng)                       # identical scenario for every system
                sysm = mk(random.Random(seed + 1))
                names[sname] = sysm.name
                for check, ok in run_scenario(sc, sysm):
                    cell = res[sname][sc.family][check]
                    cell[1] += 1
                    cell[0] += 1 if ok else 0       # None (no mechanism) counts as a failure

    out = {"seed": a.seed, "n_per_family": a.n, "backend": a.backend, "systems": names, "results": {}}
    print(f"\nHeld-out evaluation  |  {a.n} scenarios per family  |  {len(FAMILIES)} families  |  20 domains  |  seed {a.seed}\n")
    for fam in FAMILIES:
        fname = fam.__name__
        fkey = next(iter(res["darc_gold"].keys() & {k for k in res['darc_gold']}), None)
    fams = list(res["darc_gold"].keys())
    for fk in fams:
        print(f"## {fk}")
        checks = list(res["darc_gold"][fk].keys())
        print(f"{'check':<68}" + "".join(f"{names[s][:18]:>20}" for s, _ in systems))
        for c in checks:
            row = f"{c[:66]:<68}"
            for s, _ in systems:
                p, t = res[s][fk][c]
                row += f"{(100 * p / t if t else 0):>19.0f}%"
            print(row)
        print()
    print("## overall (mean over all checks)")
    for s, _ in systems:
        p = sum(v[0] for fk in res[s] for v in res[s][fk].values())
        t = sum(v[1] for fk in res[s] for v in res[s][fk].values())
        out["results"][s] = {"pass": p, "total": t, "rate": round(p / t, 4) if t else 0,
                             "by_family": {fk: {c: v for c, v in res[s][fk].items()} for fk in res[s]}}
        print(f"  {names[s]:<44} {p}/{t}  = {100 * p / t:.1f}%")
    Path(a.out).write_text(json.dumps(out, indent=1, default=lambda o: dict(o)))
    print(f"\nsaved {a.out}")
    return out


if __name__ == "__main__":
    main()
