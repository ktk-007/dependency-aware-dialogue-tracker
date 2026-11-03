"""Evaluation metrics for all systems.

Primary metrics:
  - Stale-decision detection P/R/F1
  - Unnecessary-question rate
  - Consistency violation rate
  - Dependency edge F1
  - State accuracy
  - Latency
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TurnResult:
    domain: str
    true_stale: list[str]
    pred_stale: list[str]
    true_ops: list[dict]
    pred_ops: list[dict]
    asked_question: bool
    should_ask: bool
    latency_ms: float
    violated_nodes: list[str] = field(default_factory=list)


@dataclass
class EvalMetrics:
    system_name: str
    stale_precision: float = 0.0
    stale_recall: float = 0.0
    stale_f1: float = 0.0
    unnecessary_question_rate: float = 0.0
    missed_question_rate: float = 0.0
    edge_precision: float = 0.0
    edge_recall: float = 0.0
    edge_f1: float = 0.0
    op_accuracy: float = 0.0
    avg_latency_ms: float = 0.0
    n_turns: int = 0


def _p_r_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def compute_metrics(results: list[TurnResult], system_name: str) -> EvalMetrics:
    if not results:
        return EvalMetrics(system_name=system_name)

    # Stale detection
    stale_tp = stale_fp = stale_fn = 0
    unnec_q = missed_q = 0
    edge_tp = edge_fp = edge_fn = 0
    op_correct = 0
    total_latency = 0.0

    for r in results:
        pred_set = set(r.pred_stale)
        true_set = set(r.true_stale)
        stale_tp += len(pred_set & true_set)
        stale_fp += len(pred_set - true_set)
        stale_fn += len(true_set - pred_set)

        if r.asked_question and not r.should_ask:
            unnec_q += 1
        if not r.asked_question and r.should_ask:
            missed_q += 1

        # Edge F1: compare depends_on sets
        true_edges = {(op["id"], dep) for op in r.true_ops
                      if op.get("op") == "ADD_DECISION"
                      for dep in op.get("depends_on", [])}
        pred_edges = {(op["id"], dep) for op in r.pred_ops
                      if op.get("op") == "ADD_DECISION"
                      for dep in op.get("depends_on", [])}
        edge_tp += len(true_edges & pred_edges)
        edge_fp += len(pred_edges - true_edges)
        edge_fn += len(true_edges - pred_edges)

        # Op type accuracy (exact op-type match)
        true_types = sorted(op["op"] for op in r.true_ops)
        pred_types = sorted(op["op"] for op in r.pred_ops)
        if true_types == pred_types:
            op_correct += 1

        total_latency += r.latency_ms

    n = len(results)
    sp, sr, sf1 = _p_r_f1(stale_tp, stale_fp, stale_fn)
    ep, er, ef1 = _p_r_f1(edge_tp, edge_fp, edge_fn)

    return EvalMetrics(
        system_name=system_name,
        stale_precision=round(sp, 3),
        stale_recall=round(sr, 3),
        stale_f1=round(sf1, 3),
        unnecessary_question_rate=round(unnec_q / n, 3),
        missed_question_rate=round(missed_q / n, 3),
        edge_precision=round(ep, 3),
        edge_recall=round(er, 3),
        edge_f1=round(ef1, 3),
        op_accuracy=round(op_correct / n, 3),
        avg_latency_ms=round(total_latency / n, 1),
        n_turns=n,
    )


def evaluate_system_on_dataset(
    system_fn,  # callable(graph_before_text, user_message) -> dict with pred_stale, pred_ops, asked_question
    dataset_path: str,
    system_name: str,
    n_samples: int | None = None,
) -> EvalMetrics:
    """Evaluate a system on a JSONL dataset."""
    results = []
    path = Path(dataset_path)
    if not path.exists():
        print(f"Dataset not found: {dataset_path}")
        return EvalMetrics(system_name=system_name)

    with open(path) as f:
        lines = f.readlines()

    if n_samples:
        import random
        lines = random.sample(lines, min(n_samples, len(lines)))

    for line in lines:
        ex = json.loads(line)
        true_ops = json.loads(ex["target_ops"])["ops"]

        # Compute true_stale: ops that REVISE an assumption
        true_stale = [op["id"] for op in true_ops if op["op"] == "REVISE"]
        # Should ask if there are revisions
        should_ask = len(true_stale) > 0

        t0 = time.monotonic()
        try:
            pred = system_fn(ex["graph_context"], ex["user_message"])
        except Exception as e:
            pred = {"pred_stale": [], "pred_ops": [], "asked_question": False}
        latency_ms = (time.monotonic() - t0) * 1000

        results.append(TurnResult(
            domain=ex.get("domain", "unknown"),
            true_stale=true_stale,
            pred_stale=pred.get("newly_stale", []),
            true_ops=true_ops,
            pred_ops=pred.get("ops", []),
            asked_question=pred.get("asked_question", False),
            should_ask=should_ask,
            latency_ms=latency_ms,
        ))

    return compute_metrics(results, system_name)


def print_results_table(metrics_list: list[EvalMetrics]) -> None:
    """Print a formatted comparison table."""
    header = f"{'System':<30} {'Stale-P':>8} {'Stale-R':>8} {'Stale-F1':>9} {'UQ-Rate':>8} {'Edge-F1':>8} {'Op-Acc':>7} {'Lat(ms)':>8} {'N':>5}"
    print(header)
    print("-" * len(header))
    for m in metrics_list:
        print(
            f"{m.system_name:<30} "
            f"{m.stale_precision:>8.3f} "
            f"{m.stale_recall:>8.3f} "
            f"{m.stale_f1:>9.3f} "
            f"{m.unnecessary_question_rate:>8.3f} "
            f"{m.edge_f1:>8.3f} "
            f"{m.op_accuracy:>7.3f} "
            f"{m.avg_latency_ms:>8.1f} "
            f"{m.n_turns:>5}"
        )


if __name__ == "__main__":
    # Quick sanity check with rule-based extractor
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from app.extractor import rule_extract
    from graph.engine import DependencyGraph
    from graph.tracker import Tracker
    from graph.schema import parse_ops
    import json

    def rule_system(graph_text: str, message: str) -> dict:
        # Rebuild graph from text (simplified)
        tracker = Tracker()
        # For eval, we just run rule extractor on empty graph
        ops = rule_extract(message, DependencyGraph())
        return {
            "ops": [op.model_dump() for op in ops.ops],
            "newly_stale": [],
            "asked_question": False,
        }

    print("Evaluating rule-based extractor on trip_planning data...")
    metrics = evaluate_system_on_dataset(
        rule_system,
        "data/trip_planning.jsonl",
        "Rule-based extractor",
        n_samples=100,
    )
    print_results_table([metrics])

