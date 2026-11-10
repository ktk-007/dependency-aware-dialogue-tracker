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

```bash
pip install streamlit            # the engine itself is pure standard-library Python
streamlit run app.py             # works offline, no GPU
python -m unittest discover -s tests -t . -v
python -m eval.run_eval --n 40   # held-out evaluation vs baselines
```

Real language models (optional, needed for open-ended language):

```bash
# Ollama (easiest on a 6 GB laptop GPU)
ollama pull qwen2.5:3b
python -m eval.run_eval --backend ollama --n 10
# Hugging Face, Qwen2.5-1.5B-Instruct (about 3 GB in fp16)
pip install torch transformers accelerate
python -m eval.run_eval --backend hf --n 10
```
In the app, choose the backend in the sidebar. If it fails to start, it falls back to the offline backend.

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

## Layout

```
darc2/types.py     typed model (Kind, Status, Stage, Op, Node, Edge, Event)
darc2/schema.py    loud parser: aliases, coercion, explicit rejections
darc2/graph.py     DAG, version-stamped edges, derived stale/violated, constraint arithmetic
darc2/engine.py    pipeline, transition classifier, decisions, hypotheticals, what-if simulation, traces
darc2/reply.py     deterministic reply + grounding check
darc2/backends.py  offline heuristic, Ollama, Hugging Face, scripted (tests)
eval/              scenario generator, baselines, runner
tests/             regression + trace tests
app.py             Streamlit demo
```
