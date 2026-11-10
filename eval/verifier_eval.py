"""Measure the verifier against the regex cues on natural, hand-written cases (eval/verifier_cases.json).

    python -m eval.verifier_eval                          # regex baseline only (no weights needed)
    python -m eval.verifier_eval --nli                    # + zero-shot DeBERTa NLI  (downloads ~700 MB once)
    python -m eval.verifier_eval --nli --act-model models/acts-deberta   # + fine-tuned act head

The cases were written by hand in ordinary phrasing, not generated from templates and not tuned to the regex.
Report the numbers you get, including the ones that look bad."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from darc2.engine import CHANGE_CUES, CORRECTION_CUES, HEDGE_CUES
from darc2.verifier import decide_act

LABELS = ["change", "correction", "hedge", "firm"]


def regex_label(text: str) -> str:
    if HEDGE_CUES.search(text) and not CORRECTION_CUES.search(text):
        return "hedge"
    if CORRECTION_CUES.search(text):
        return "correction"
    if CHANGE_CUES.search(text):
        return "change"
    return "firm"


def report(name, gold, pred, labels):
    acc = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    print(f"\n{name}: accuracy {acc:.3f}  (n={len(gold)})")
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        pr, rc = tp / (tp + fp or 1), tp / (tp + fn or 1)
        print(f"   {lab:<14} P {pr:.2f}  R {rc:.2f}  F1 {2 * pr * rc / ((pr + rc) or 1):.2f}")
    conf = Counter((g, p) for g, p in zip(gold, pred) if g != p)
    if conf:
        print("   most common confusions (gold -> predicted):", ", ".join(f"{g}->{p} x{n}" for (g, p), n in conf.most_common(4)))
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--act-model", default=None)
    a = ap.parse_args()
    cases = json.loads((Path(__file__).with_name("verifier_cases.json")).read_text())
    acts, rels = cases["acts"], cases["relations"]
    gold = [c["label"] for c in acts]
    out = {"regex_acts": report("Act classification, regex cues (no model)", gold, [regex_label(c["text"]) for c in acts], LABELS)}

    if a.nli:
        from darc2.verifier import DEFAULT_NLI, NLIVerifier
        v = NLIVerifier(a.model or DEFAULT_NLI, act_model=a.act_model)
        print("\nverifier:", v.name, "on", v.device)
        pred, abst = [], 0
        for c in acts:
            label, scores = decide_act(v.acts(c["text"], c["earlier"]))
            if label is None:
                abst += 1
                label = regex_label(c["text"])            # exactly what the engine does when the verifier abstains
            pred.append(label)
        out["verifier_acts"] = report(f"Act classification, {v.name} (abstains to regex on {abst}/{len(acts)})", gold, pred, LABELS)
        rg = [c["label"] for c in rels]
        rp = []
        for c, r in zip(rels, v.relations([(c["premise"], c["hypothesis"]) for c in rels])):
            rp.append(max(r, key=r.get))
        out["verifier_relations"] = report("Relation (entailment / neutral / contradiction)", rg, rp,
                                           ["entailment", "neutral", "contradiction"])
        rc = [c for c in rels if c["label"] == "contradiction"]
        hits = sum(1 for c, r in zip(rc, v.relations([(c["premise"], c["hypothesis"]) for c in rc])) if r["contradiction"] >= 0.9)
        fps = sum(1 for c, r in zip([c for c in rels if c["label"] != "contradiction"],
                                    v.relations([(c["premise"], c["hypothesis"]) for c in rels if c["label"] != "contradiction"]))
                  if r["contradiction"] >= 0.9)
        print(f"\nAt the engine's conflict threshold (0.90): conflicts found {hits}/{len(rc)}, false conflicts {fps}/{len(rels) - len(rc)}")
        out["conflict_threshold"] = {"found": hits, "of": len(rc), "false_conflicts": fps}
    Path(__file__).with_name("verifier_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
