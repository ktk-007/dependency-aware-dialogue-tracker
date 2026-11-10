# DARC V2: Dependency-Aware Dialogue State Tracking

**Problem statement:** *Dependency-Aware Dialogue State Tracking for Assumption and Decision Consistency.*

When a user changes an assumption mid-conversation, every decision that rested on it silently becomes
questionable. Flat slot memory overwrites the value and forgets the consequences; chat-history memory keeps
everything and resolves nothing. DARC V2 keeps a **dependency graph of facts, assumptions, constraints and decisions**,
tells you exactly which decisions are now **stale** or **violated**, keeps the full history, and refuses to
confuse a revision, a correction, a contradiction, a retraction and a what-if.

## The one design rule

> **The language model proposes meaning. A deterministic engine enforces integrity.**

```
user text ─► backend.propose ─► raw output ─► schema parser ─► validator ─► transition classifier ─► graph
   (LLM: Qwen/Ollama/offline)     (kept)      (alias or reject)  (shape)     (logged, never hidden)    │
                                                                                                        ▼
   reply ◄─ grounding check ◄─ state context ◄─ derived STALE / VIOLATED flags ◄─ immutable event log
```

Every stage is recorded in a `TurnTrace` and shown in the app's **Pipeline inspector**.

## What changed from V1 (each item is a failure from the project record)

| V1 problem | V2 mechanism |
|---|---|
| Model emitted `HYPOTHETICAL`, parser returned an empty list | `schema.py`: every operation is mapped through an alias table or **rejected with a reason**. Tested: `len(parsed) + len(rejected) == len(emitted)` |
| Validator re-interpreted operations from label matches | Identity is `(subject, attribute)` for facts and `(subject, attribute, option)` for decisions. Reclassification (e.g. ADD to REVISE) is a separate, logged **classifier** step that uses discourse cues, never similarity |
| Alternatives summed as if all were bought | Candidates are `CONSIDERED`; only `SELECTED+` decisions count in constraint arithmetic. Facts about an option count only once it is selected. Exclusive groups displace, not add |
| Every active constraint attached to every decision | No automatic fan-out. Edges come only from explicit `depends_on` or a grounded rule (a decision depends on facts about the entity it picks) and each edge records its evidence |
| Contradiction was rejected as "stale" | Incompatible claims coexist as `DISPUTED`, neither overwrites, and the engine asks which is right |
| Hypotheticals could touch real state | Stored separately; the engine **simulates on a cloned graph** and previews what would break or resolve; `CONFIRM` adopts one |
| Reply repeated old context | Reply is checked against committed state (superseded numbers, ignored violations, unasked questions, hypotheticals-as-fact) and replaced by a deterministic reply on failure |
| Propagation bookkeeping | Staleness is **derived** from edge version stamps, not pushed through the graph, so it is order-independent and auditable |

## Run it

The product is a normal chat bot with a DARC layer behind it. The engine is plain standard-library Python.

```bash
python -m darc2.server                         # auto-detects Ollama; otherwise offline (state tracking only)
# open http://127.0.0.1:8000
python -m unittest discover -s tests -t . -v   # 48 tests, includes a guard against domain words in darc2/
```

Real language model (needed for open-ended chat; the offline mode cannot chat, it only tracks state):

```bash
ollama pull qwen2.5:3b
python -m darc2.server --backend ollama --model qwen2.5:3b
```

DeBERTa verifier (acts, conflicts, reply check). Needs `pip install torch transformers`:

```bash
python -m darc2.server --backend ollama --model qwen2.5:3b --verifier nli
python -m eval.verifier_eval --nli                 # measure zero-shot DeBERTa on 40 hand-written cases
python -m train.train_acts --out runs/acts         # optional fine-tune of microsoft/deberta-v3-base
python -m darc2.server --verifier nli --act-model runs/acts
```

Use it as a plugin on any existing bot:

```python
from darc2 import wrap
chat = wrap(my_chat_fn)            # my_chat_fn(messages) -> str ; returns the same bot with consistent state
```
HTTP form: `POST /api/plugin/observe` and `/api/plugin/guard`.

The UI: chat with inline tags, and a right panel with Graph (free-drag workspace), State, Preferences, History, Analysis.
`app.py` (Streamlit) is the older demo and is kept only for reference.

## What the evidence does and does not show

* `tests/`: 30+ deterministic tests, including the seven-turn trace from the project record replayed with messy model output.
* `eval/`: a procedural generator with 8 scenario families over 20 unrelated domains. The domains exist only in
  the generator; `darc2/` contains no domain vocabulary. Baselines: overwrite-style flat memory and an append-only log.
* **Caveats, stated plainly.**
  * The generator and the engine were written by the same author, and the offline backend was written against the same
    sentence shapes. A 100% score therefore shows the state-management semantics are internally consistent and
    domain-neutral. It does **not** show open-ended language understanding.
  * Baselines get the clean gold operations and score 0 on mechanisms they lack (constraints, staleness, what-if).
    That is a capability comparison, not a language-understanding comparison.
  * The claim that matters for the presentation, *"better than existing approaches at consistency"*, needs the Qwen/Ollama
    run on your machine. Run `python -m eval.run_eval --backend ollama` and report those numbers, including failures.
  * Extraction quality of a 1.5B to 3B model is the expected bottleneck. The trace inspector shows exactly where.


## Live test on a real model (Qwen 2.5 7B via Ollama + DeBERTa-v3, RTX 4050 6 GB)

`python -m eval.live_conv` replays a conversation against the running server and prints what was understood each turn
(`eval/conv_car.json` is a second domain; the default is a laptop conversation).

What held up on a domain the engine was never tuned for (buying a car): a limit stated as "15 lakhs"; needs tracked as
facts; a considered then selected option; the selected option's price flagged as breaking the limit and said so in
natural language; a switch of option displacing the earlier one; "22,00,000" not mistaken for a typo; "I don't like X"
stored as a negative preference.

Fixes that came directly from live failures (each has a regression test in `tests/test_repair.py`): a limit restated by
the model as a "contradiction" of itself; an item's price mistaken for a new budget; units the user never said; a number
the model converted but kept the old unit; a what-if left behind after it was committed; a reply check that rejected
honest reports of a violation; DeBERTa judging two independent needs as contradictory (now needs both directions).

Known limits, stated plainly:
* Tested live on two conversations only. Unusual phrasing can still be missed or mis-filed.
* Qwen 3B returned no usable tracking; 7B is the smallest model that works. Each reply takes about 10 to 25 seconds
  (two model calls plus the DeBERTa check on CPU).
* The chat model's own product knowledge (specs, prices) can be wrong; DARC tracks what the user said, not product facts.
* Preference scoping and wording are sometimes odd ("not bulky" for "I don't like bulky ones").

## Layout

```
darc2/types.py     typed model (Kind, Status, Stage, Op, Node, Edge, Event)
darc2/schema.py    loud parser: aliases, coercion, explicit rejections
darc2/graph.py     DAG, version-stamped edges, derived stale/violated, constraint arithmetic
darc2/engine.py    pipeline, transition classifier, decisions, hypotheticals, what-if simulation, traces
darc2/reply.py     reply grounding check, fallback template
darc2/session.py   chat pipeline: observe, prompt, model reply, check, regenerate
darc2/prefs.py     Preference State
darc2/verifier.py  DeBERTa verifier
darc2/server.py   HTTP API + UI host
ui/                single-page UI
train/             act-head fine-tuning
darc2/backends.py  offline heuristic, Ollama, Hugging Face, scripted (tests)
eval/              scenario generator, baselines, runner
tests/             regression + trace tests
app.py             Streamlit demo
```


## Recorded demos

`ui/saved/*.json` are real conversations recorded with Qwen 2.5 7B + DeBERTa (laptop, car, and a phone stress test that
tries to confuse the bot). They appear at the top of the sidebar under "Recorded demos", open instantly (also offline)
and are read-only. Record your own with
`python -m eval.record_demo <name> "<title>" <lines.json|laptop>` while the server is running.
