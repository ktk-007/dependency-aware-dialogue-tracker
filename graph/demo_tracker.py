import json

from graph.scenario import TURNS
from graph.schema import parse_ops
from graph.tracker import Tracker

t = Tracker()
for sentence, ops in TURNS:
    print(f"\nUSER: {sentence}")
    rep = t.apply(parse_ops(json.dumps({"ops": ops})))
    if rep.newly_stale:
        print("  possibly affected:", rep.newly_stale)
    for r in rep.results:
        print(f"  {r.node_id}: {r.verdict.value} - {r.reason}")
    for e in rep.errors:
        print("  ERROR:", e)

print("\n" + t.graph.to_text())