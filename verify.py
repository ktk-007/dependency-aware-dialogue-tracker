"""Quick verification script."""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, '.')

from graph.tracker import Tracker
from graph.schema import parse_ops
from app.ask_policy import decide, format_question, Policy
import json

REPLAY = json.load(open('replay/demo_replay.json'))
t = Tracker()
for turn in REPLAY:
    ops = parse_ops(json.dumps({'ops': turn['ops']}))
    rep = t.apply(ops)
    stale_str = f'stale={rep.newly_stale}' if rep.newly_stale else ''
    violated = [r for r in rep.results if r.verdict.value=='violated']
    viol_str = f'VIOLATED={[r.node_id for r in violated]}' if violated else ''
    msg = turn['user'][:55]
    print(f'  > {msg}')
    if stale_str:
        print(f'    {stale_str}')
    if viol_str:
        print(f'    {viol_str}')

print()
print(t.graph.to_text())
print()

t2 = Tracker()
print("=== Ask Policy ===")
for turn in REPLAY:
    ops = parse_ops(json.dumps({'ops': turn['ops']}))
    rep = t2.apply(ops)
    policy, nodes = decide(rep, t2.graph)
    if policy != Policy.SILENT:
        q = format_question(policy, nodes, t2.graph)
        msg = turn['user'][:40]
        print(f'[{policy.value}] {msg}')
        print(f'  -> {q[:120]}')

