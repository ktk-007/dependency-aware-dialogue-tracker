"""Paired DST evaluation on MultiWOZ 2.4: Base LM alone vs Base LM + DARC (same LM, same dialogues, same scoring).

Usage: python -m eval.run_dst_eval --split val --n 40 --arms A,B,C
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")

from darc.lm import DEFAULT_MODEL, QwenLM
from darc.slots import gold_states, load_dialogs
from darc.trackers import run_carry, run_darc, run_full

ROOT = Path(__file__).parent.parent


def _ok(slot, val, gold):
    return slot in gold and val in gold[slot]


def score(dialogs, preds) -> dict:
    turns = jga = tp = fp = fn = 0
    rev_tot = rev_ok = reg_tot = reg_bad = 0
    for d, p in zip(dialogs, preds):
        gold = gold_states(d)
        for t, (g, pr) in enumerate(zip(gold, p)):
            turns += 1
            jga += int(set(g) == set(pr) and all(pr[s] in g[s] for s in pr))
            c = sum(1 for s, v in pr.items() if _ok(s, v, g))
            tp += c
            fp += len(pr) - c
            fn += len(g) - sum(1 for s in g if s in pr and pr[s] in g[s])
            if t:
                prev_g, prev_p = gold[t - 1], p[t - 1]
                for s in g:
                    if s in prev_g and not (g[s] & prev_g[s]):          # user revised an earlier value
                        rev_tot += 1
                        rev_ok += int(s in pr and pr[s] in g[s])
                    elif s in prev_g and (g[s] & prev_g[s]) and _ok(s, prev_p.get(s), prev_g):
                        reg_tot += 1                                      # was right, unchanged by user
                        reg_bad += int(not (s in pr and pr[s] in g[s]))   # ...did the tracker lose it?
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "turns": turns, "JGA": jga / turns, "slot_P": prec, "slot_R": rec,
        "slot_F1": 2 * prec * rec / max(prec + rec, 1e-9),
        "revision_acc": rev_ok / max(rev_tot, 1), "revision_n": rev_tot,
        "regression_rate": reg_bad / max(reg_tot, 1), "regression_n": reg_tot,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quant", default="fp16")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dialogs = load_dialogs(a.split, a.n, seed=0)
    print(f"{a.split}: {len(dialogs)} dialogues, {sum(len(gold_states(d)) for d in dialogs)} turns", flush=True)
    lm = QwenLM(a.model, quant=a.quant)
    runners = {
        "A": ("Base: full-history LM", lambda: run_full(lm, dialogs)),
        "B": ("Base: state-carry LM", lambda: run_carry(lm, dialogs)),
        "C": ("Base + DARC", lambda: run_darc(lm, dialogs, gate=True)),
        "C0": ("Base + DARC (no evidence gate)", lambda: run_darc(lm, dialogs, gate=False)),
    }
    results = {}
    for arm in a.arms.split(","):
        name, fn = runners[arm]
        t0 = time.time()
        preds = fn()
        res = score(dialogs, preds)
        res["seconds"] = round(time.time() - t0, 1)
        res["name"] = name
        results[arm] = res
        print(f"[{arm}] {name}: JGA={res['JGA']:.3f} slotF1={res['slot_F1']:.3f} (P={res['slot_P']:.3f} "
              f"R={res['slot_R']:.3f}) rev_acc={res['revision_acc']:.3f}(n={res['revision_n']}) "
              f"regress={res['regression_rate']:.3f} {res['seconds']}s", flush=True)
        if a.out:
            Path(ROOT / a.out).write_text(json.dumps(
                {"model": a.model, "quant": a.quant, "split": a.split, "n_dialogs": len(dialogs), "results": results},
                indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

