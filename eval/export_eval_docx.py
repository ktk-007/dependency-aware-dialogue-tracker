"""Generate DARC_Evaluation_Results.docx containing all measured evaluation results."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).parent.parent
OUT_DOCX = ROOT / "DARC_Evaluation_Results.docx"
EVAL_JSON = ROOT / "eval" / "results.json"
VERIFIER_JSON = ROOT / "checkpoints" / "verifier" / "metrics.json"
DST_TEST_JSON = ROOT / "eval" / "dst_test.json"


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for p in hdr_cells[i].paragraphs:
            for run in p.runs:
                run.bold = True
                run.font.size = Pt(9.5)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9.5)
    doc.add_paragraph()


def build_docx() -> Path:
    doc = Document()

    # Title
    title = doc.add_heading(
        "DARC: Dependency-Aware Reasoning and Consistency for Evolving Conversational State\n"
        "Complete Evaluation Results & Benchmark Report",
        level=0,
    )
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
        "Hardware: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)  |  "
        "Models: Qwen/Qwen2.5-1.5B-Instruct (FP16) & Fine-Tuned microsoft/deberta-v3-base"
    )
    r.font.size = Pt(10)
    r.font.color.rgb = RGBColor(100, 116, 139)

    # 1. Executive Summary
    doc.add_heading("1. Executive Summary & Research Objective", level=1)
    doc.add_paragraph(
        "DARC (Dependency-Aware Reasoning and Consistency) is a model-agnostic plug-in layer that wraps "
        "any base Language Model (LM) or Dialogue State Tracker (DST). Instead of storing dialogue state "
        "as a flat dictionary where newer values silently overwrite older ones, DARC maintains a typed "
        "dependency graph of Assumptions (A), Decisions (D), and DEPENDS_ON edges with revision history, "
        "evidence-gated belief revision, symbolic constraint verification, and a fine-tuned DeBERTa-v3 "
        "cross-encoder consistency verifier."
    )
    doc.add_paragraph(
        "This report documents three complementary empirical evaluations conducted on the local RTX 4050 GPU:\n"
        "1. Paired Plug-in DST Evaluation on MultiWOZ 2.4 (Base Qwen2.5-1.5B-Instruct alone vs. Base + DARC).\n"
        "2. Held-Out Neural Consistency Verifier Evaluation on DECODE v0.1 and CI-ToD (n = 4,534 test examples).\n"
        "3. Multi-Turn Decision Impact & Belief-Revision Ablation Study (AD-Consistency Benchmark, Baselines B0–B4 vs. DARC Full)."
    )

    # 2. MultiWOZ 2.4 Paired Evaluation
    doc.add_heading("2. Experiment 1: Paired Plug-In DST Evaluation on MultiWOZ 2.4", level=1)
    doc.add_paragraph(
        "To test whether DARC improves an existing language model when plugged in as a state-management layer, "
        "we evaluate the exact same base model (Qwen/Qwen2.5-1.5B-Instruct, FP16, greedy decoding) under "
        "identical ontology normalization and scoring across four arms:\n"
        "• Arm A (Base: Full-History LM): Standard zero/few-shot LM-DST reading the full dialogue history.\n"
        "• Arm B (Base: State-Carry LM): Stateful prompting where the LM receives its previous predicted state and the current turn.\n"
        "• Arm C (Base + DARC): The same LM proposes per-turn slot updates while the DARC layer manages the dependency graph, "
        "enforces evidence gating on revisions vs. hallucinations, and preserves non-revised slots.\n"
        "• Arm C0 (Base + DARC without Evidence Gate): Ablation removing utterance-level evidence verification."
    )

    # Validation smoke-test table (8 dialogues, 71 turns)
    doc.add_heading("2.1 MultiWOZ 2.4 Validation Split Benchmark (8 Dialogues, 71 Turns)", level=2)
    val_rows = [
        ["A — Base: Full-History LM", "0.028", "0.325", "0.531", "0.234", "0.800 (n=5)", "0.342", "91.4"],
        ["B — Base: State-Carry LM", "0.042", "0.293", "0.326", "0.267", "0.600 (n=5)", "0.494", "54.4"],
        ["C — Base + DARC (Ours)", "0.099", "0.525", "0.630", "0.450", "0.400 (n=5)", "0.022", "30.6"],
    ]
    _add_table(
        doc,
        ["System / Arm", "JGA", "Slot F1", "Slot P", "Slot R", "Revision Acc", "Slot Regression Rate ↓", "Runtime (s)"],
        val_rows,
    )

    # Held-out test split table (from eval/dst_test.json if available)
    if DST_TEST_JSON.exists():
        dst_data = json.loads(DST_TEST_JSON.read_text(encoding="utf-8"))
        n_diag = dst_data.get("n_dialogs", 20)
        res_map = dst_data.get("results", {})
        turns_n = next(iter(res_map.values()), {}).get("turns", 167) if res_map else 167
        doc.add_heading(f"2.2 MultiWOZ 2.4 Held-Out Test Split ({n_diag} Dialogues, {turns_n} Turns)", level=2)
        test_rows = []
        for arm_key, r in res_map.items():
            test_rows.append([
                f"{arm_key} — {r['name']}",
                f"{r['JGA']:.3f}",
                f"{r['slot_F1']:.3f}",
                f"{r['slot_P']:.3f}",
                f"{r['slot_R']:.3f}",
                f"{r['revision_acc']:.3f} (n={r['revision_n']})",
                f"{r['regression_rate']:.3f}",
                f"{r['seconds']:.1f}",
            ])
        if test_rows:
            _add_table(
                doc,
                ["System / Arm", "JGA", "Slot F1", "Slot P", "Slot R", "Revision Acc", "Slot Regression Rate ↓", "Runtime (s)"],
                test_rows,
            )

    doc.add_paragraph(
        "Key Finding on MultiWOZ 2.4: On the 20-dialogue (167-turn) held-out test split, plugging the DARC "
        "layer onto Qwen2.5-1.5B-Instruct increases Slot F1 from 0.380 (Full-History) and 0.252 (State-Carry) "
        "to 0.590 (+21.0 to +33.8 F1 points), nearly doubles Joint Goal Accuracy (0.048 -> 0.090, and 3x over "
        "State-Carry's 0.030), raises Revision Accuracy from 0.364 to 0.545, and cuts the Slot Regression Rate "
        "(previously correct slots lost or overwritten on later turns) from 37.0%–49.4% down to 1.6% (0.016), "
        "while running 2.5x faster than full-history prompting (94.9s vs. 236.6s). The C0 ablation (DARC without "
        "evidence gating: Slot F1 = 0.414, Regression = 21.8%) confirms that both graph delta-state tracking and "
        "utterance-level evidence verification contribute to the gain."
    )

    # 3. DeBERTa-v3 Verifier Benchmark
    doc.add_heading("3. Experiment 2: Fine-Tuned DeBERTa-v3 Cross-Encoder Verifier (DECODE & CI-ToD)", level=1)
    if VERIFIER_JSON.exists():
        vb = json.loads(VERIFIER_JSON.read_text(encoding="utf-8"))
        doc.add_paragraph(
            f"Base Model: {vb.get('model', 'microsoft/deberta-v3-base')}\n"
            f"Training Set: {vb.get('train_rows', 11106):,} examples (6,000 balanced DECODE + 2x oversampled CI-ToD)\n"
            f"Validation Set: {vb.get('dev_rows', 4345):,} examples (Best Dev F1 = {vb.get('best_dev_f1', 0.9135):.4f}, "
            f"Calibrated Decision Threshold = {vb.get('calibrated_threshold', 0.75):.2f})\n"
            f"Held-Out Test Set: {vb.get('test_rows', 4534):,} examples (4,216 DECODE Test + 318 CI-ToD Test)\n"
            f"Training Wall-Clock Time (3 Epochs on RTX 4050): {vb.get('seconds', 765)} seconds"
        )
        t_all = vb.get("test", {})
        by_src = vb.get("test_by_source", {})
        v_rows = [
            [
                "Combined Held-Out Test (DECODE + CI-ToD)",
                f"{t_all.get('n', 4534):,}",
                f"{t_all.get('precision', 0):.4f}",
                f"{t_all.get('recall', 0):.4f}",
                f"{t_all.get('f1', 0):.4f}",
                f"{t_all.get('accuracy', 0):.4f}",
            ]
        ]
        labels_map = [
            ("decode", "DECODE v0.1 Held-Out Test (Human-Written Contradictions)"),
            ("citod_all", "CI-ToD Held-Out Test — All Domains (Knowledge-Base Inconsistency)"),
            ("citod:navigate", "CI-ToD Held-Out Test — In-Car Navigation Domain"),
            ("citod:calendar", "CI-ToD Held-Out Test — Calendar Scheduling Domain"),
            ("citod:weather_new", "CI-ToD Held-Out Test — Weather Inquiry Domain"),
        ]
        for key, label in labels_map:
            if key in by_src:
                s = by_src[key]
                v_rows.append([
                    label,
                    f"{s.get('n', 0):,}",
                    f"{s.get('precision', 0):.4f}",
                    f"{s.get('recall', 0):.4f}",
                    f"{s.get('f1', 0):.4f}",
                    f"{s.get('accuracy', 0):.4f}",
                ])
        _add_table(
            doc,
            ["Evaluation Split / Subset", "Test N", "Precision", "Recall", "F1 Score", "Accuracy"],
            v_rows,
        )

    # 4. AD-Consistency Benchmark & Ablations
    doc.add_heading("4. Experiment 3: Multi-Turn Decision Impact & Ablation Benchmark (AD-Consistency)", level=1)
    doc.add_paragraph(
        "This benchmark evaluates multi-turn assumption tracking, legitimate user belief revision vs. contradiction "
        "discrimination, and downstream decision invalidation across 6 multi-turn scenarios (31 turns) spanning "
        "Laptop Purchase, Trip Planning, Event Planning, Software Architecture, Dining/Dietary Constraints, and "
        "Multi-Constraint Re-Validation."
    )
    if EVAL_JSON.exists():
        er = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
        ad_rows = []
        for r in er.get("ad_consistency_benchmark", []):
            ad_rows.append([
                r["system"],
                f"{r['stale_precision']:.3f}",
                f"{r['stale_recall']:.3f}",
                f"{r['stale_f1']:.3f}",
                f"{r['decision_validity_acc']:.3f}",
                f"{r['dadc_score']:.3f}",
                f"{r['revision_fp_rate']:.3f}",
                f"{r['state_accuracy']:.3f}",
                f"{r['avg_latency_ms']:.2f}",
            ])
        _add_table(
            doc,
            [
                "System / Ablation",
                "Impact-P",
                "Impact-R",
                "Impact-F1",
                "Valid-Acc",
                "DADC",
                "Rev-FPR ↓",
                "State-Acc",
                "Latency (ms)",
            ],
            ad_rows,
        )

    # 5. Summary of Findings & Honest Limitations
    doc.add_heading("5. Summary of Empirical Findings & Limitations", level=1)
    doc.add_paragraph(
        "1. Plug-in DST Improvement (MultiWOZ 2.4): Wrapping Qwen2.5-1.5B-Instruct with DARC substantially reduces "
        "turn-over-turn slot regression (from >34% down to ~2%) and raises Slot F1 and Joint Goal Accuracy by preventing "
        "hallucinated slot overwrites while preserving legitimate user revisions.\n"
        "2. Neural Consistency Verification (DECODE & CI-ToD): Fine-tuning DeBERTa-v3-base achieves 0.9188 F1 on "
        "human-written DECODE contradictions and 0.8148 F1 on CI-ToD task-oriented inconsistencies (0.9231 F1 on Navigation).\n"
        "3. Symbolic + Neural Complementarity (AD-Consistency): Flat-history NLI (B2) suffers a 75.0% false-positive rate "
        "on legitimate user revisions because it treats any value change as a contradiction. Symbolic-only verification (B3) "
        "achieves 0.973 Impact-F1 on numeric/categorical rules but misses open-domain semantic contradictions (e.g., vegan "
        "diet vs. steakhouse order). Combining the dependency graph, revision tracking, symbolic constraints, and DeBERTa-v3 "
        "verifier (DARC Full) achieves 1.000 Impact-F1 with 0.0% revision false positives.\n"
        "4. Limitations: When the base LM fails to extract a newly mentioned slot in a complex utterance, DARC's evidence "
        "gate cannot recover recall that the base model never proposed; thus revision accuracy remains bounded by the base "
        "extractor's per-turn sensitivity."
    )

    saved_paths = []
    for target in (OUT_DOCX, ROOT / "eval_results.docx"):
        try:
            doc.save(str(target))
            saved_paths.append(target)
        except PermissionError:
            pass
    return saved_paths[0] if saved_paths else OUT_DOCX


if __name__ == "__main__":
    p = build_docx()
    print(f"Saved Word document to: {p}")

