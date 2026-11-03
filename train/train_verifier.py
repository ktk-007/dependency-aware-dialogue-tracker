"""Fine-tune a DeBERTa-v3 cross-encoder as the neural consistency verifier (RTX 4050, 6 GB).

  python -m train.train_verifier --model microsoft/deberta-v3-base --epochs 3
Outputs: checkpoints/verifier/ (model + tokenizer) and checkpoints/verifier/metrics.json
(precision / recall / F1 per split and per source, on the held-out test split).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from train.verifier_data import load_all


def encode(tok, rows, max_len):
    return tok([r["context"] for r in rows], [r["statement"] for r in rows],
               truncation="only_first", max_length=max_len, padding=False)


class DS(torch.utils.data.Dataset):
    def __init__(self, tok, rows, max_len):
        self.enc, self.labels = encode(tok, rows, max_len), [r["label"] for r in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def get_probs_and_gold(model, loader, device):
    model.eval()
    probs, gold = [], []
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**{k: v for k, v in b.items() if k != "labels"}).logits
            p_pos = torch.softmax(logits.float(), dim=-1)[:, 1]
            probs += p_pos.tolist()
            gold += b["labels"].tolist()
    return probs, gold


def metrics_at_threshold(gold, probs, threshold: float = 0.5):
    preds = [1 if p >= threshold else 0 for p in probs]
    p, r, f, _ = precision_recall_fscore_support(gold, preds, average="binary", zero_division=0)
    return {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f), 4),
        "accuracy": round(float(np.mean(np.array(preds) == np.array(gold))), 4),
        "threshold": round(float(threshold), 3),
        "n": len(gold),
    }, preds


def find_best_threshold(gold, probs) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.25, 0.75, 51):
        preds = [1 if p >= t else 0 for p in probs]
        _, _, f, _ = precision_recall_fscore_support(gold, preds, average="binary", zero_division=0)
        if f > best_f1:
            best_f1, best_t = float(f), float(t)
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_train", type=int, default=0, help="cap train rows (quick timing run)")
    ap.add_argument("--max_eval", type=int, default=0, help="cap dev/test rows for timing run")
    ap.add_argument("--decode_train_cap", type=int, default=6000,
                    help="max DECODE train examples to balance with CI-ToD (0 = all 27k)")
    ap.add_argument("--citod_oversample", type=int, default=2,
                    help="oversample factor for CI-ToD train examples")
    ap.add_argument("--out", default="checkpoints/verifier")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_decode", action="store_true")
    ap.add_argument("--no_citod", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    data = load_all(use_decode=not a.no_decode, use_citod=not a.no_citod)
    if not data["train"]:
        raise SystemExit("No training data found under data/external/. See train/verifier_data.py")

    citod_tr = [r for r in data["train"] if r["source"].startswith("citod")]
    decode_tr = [r for r in data["train"] if r["source"] == "decode"]
    if a.decode_train_cap and len(decode_tr) > a.decode_train_cap:
        pos = [r for r in decode_tr if r["label"] == 1]
        neg = [r for r in decode_tr if r["label"] == 0]
        random.shuffle(pos)
        random.shuffle(neg)
        half = a.decode_train_cap // 2
        decode_tr = pos[:half] + neg[:half]
    data["train"] = citod_tr * max(1, a.citod_oversample) + decode_tr
    random.shuffle(data["train"])

    if a.max_train:
        data["train"] = data["train"][: a.max_train]
    if a.max_eval:
        random.shuffle(data["dev"])
        data["dev"] = data["dev"][: a.max_eval]
        random.shuffle(data["test"])
        data["test"] = data["test"][: a.max_eval]

    pos_count = sum(r["label"] for r in data["train"])
    neg_count = len(data["train"]) - pos_count
    print("Split sizes:", {k: len(v) for k, v in data.items()},
          f"(train pos={pos_count}, neg={neg_count})", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2, dtype=torch.float32
    ).to(device).float()

    class_weight = torch.tensor(
        [1.0, max(1.0, neg_count / max(1, pos_count))], dtype=torch.float32, device=device
    )
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)

    def collate(batch):
        labels = torch.tensor([b.pop("labels") for b in batch], dtype=torch.long)
        out = tok.pad(batch, return_tensors="pt")
        out["labels"] = labels
        return out

    tr = DataLoader(DS(tok, data["train"], a.max_len), batch_size=a.batch, shuffle=True, collate_fn=collate)
    dv = DataLoader(DS(tok, data["dev"], a.max_len), batch_size=a.batch * 2, collate_fn=collate) if data["dev"] else None
    te = DataLoader(DS(tok, data["test"], a.max_len), batch_size=a.batch * 2, collate_fn=collate) if data["test"] else None

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = max(1, a.epochs * len(tr) // a.accum)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.06 * steps)), steps)
    best, best_thr, t0 = -1.0, 0.5, time.time()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    for ep in range(a.epochs):
        model.train()
        opt.zero_grad()
        running_loss = 0.0
        for i, b in enumerate(tr):
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**b).logits
                loss = loss_fn(logits.float(), labels) / a.accum
            loss.backward()
            running_loss += loss.item() * a.accum
            if (i + 1) % a.accum == 0 or (i + 1) == len(tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if (i + 1) % 100 == 0 or i == 0:
                avg_l = running_loss / (i + 1)
                print(f"ep{ep} step{i+1}/{len(tr)} loss={loss.item()*a.accum:.4f} avg={avg_l:.4f} t={time.time()-t0:.0f}s", flush=True)
        if dv:
            dv_probs, dv_gold = get_probs_and_gold(model, dv, device)
            thr = find_best_threshold(dv_gold, dv_probs)
            m, _ = metrics_at_threshold(dv_gold, dv_probs, thr)
            print(f"epoch {ep} dev: {m}", flush=True)
            if m["f1"] > best:
                best = m["f1"]
                best_thr = thr
                model.save_pretrained(a.out)
                tok.save_pretrained(a.out)
        else:
            model.save_pretrained(a.out)
            tok.save_pretrained(a.out)

    # Final: reload best checkpoint, evaluate once on test using dev-calibrated threshold.
    model = AutoModelForSequenceClassification.from_pretrained(
        a.out, dtype=torch.float32
    ).to(device).float()
    report = {
        "model": a.model,
        "train_rows": len(data["train"]),
        "dev_rows": len(data["dev"]),
        "test_rows": len(data["test"]),
        "best_dev_f1": round(float(best), 4),
        "calibrated_threshold": round(float(best_thr), 3),
        "seconds": round(time.time() - t0),
    }
    if te:
        te_probs, te_gold = get_probs_and_gold(model, te, device)
        report["test"], preds = metrics_at_threshold(te_gold, te_probs, best_thr)
        by_src = {}
        for r, p in zip(data["test"], preds):
            by_src.setdefault(r["source"], []).append((r["label"], p))
            if r["source"].startswith("citod:"):
                by_src.setdefault("citod_all", []).append((r["label"], p))
        report["test_by_source"] = {}
        for s, v in by_src.items():
            p, r_val, f, _ = precision_recall_fscore_support(
                [g for g, _ in v], [p for _, p in v], average="binary", zero_division=0
            )
            acc = float(np.mean([g == p for g, p in v]))
            report["test_by_source"][s] = {
                "precision": round(float(p), 4),
                "recall": round(float(r_val), 4),
                "f1": round(float(f), 4),
                "accuracy": round(float(acc), 4),
                "n": len(v),
            }
    Path(a.out, "metrics.json").write_text(json.dumps(report, indent=2))
    print("FINAL REPORT:")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
