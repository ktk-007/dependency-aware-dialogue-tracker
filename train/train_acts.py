"""Fine-tune DeBERTa-v3 as the user-act head (change | correction | hedge | firm).

    pip install torch transformers accelerate
    python -m train.train_acts --out models/acts-deberta --epochs 3
    # then:  python -m darc2.server --verifier nli --act-model models/acts-deberta

Runs on a 6 GB laptop GPU with deberta-v3-base at batch 16, max length 96 (about 10 minutes for the default data).
Reports accuracy and per-class F1 on held-out DOMAINS and held-out TEMPLATES. Report these numbers as they are."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from train.act_data import LABELS, build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="microsoft/deberta-v3-base")
    ap.add_argument("--out", default="models/acts-deberta")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-train", type=int, default=600)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(a.seed)
    train, test, meta = build(a.seed, a.n_train)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.bs - 1) // a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")

    def batches(rows, shuffle):
        idx = list(range(len(rows)))
        if shuffle:
            random.Random(a.seed).shuffle(idx)
        for i in range(0, len(idx), a.bs):
            b = [rows[j] for j in idx[i:i + a.bs]]
            enc = tok([r["text"] for r in b], [r["earlier"] for r in b], return_tensors="pt", padding=True,
                      truncation=True, max_length=96).to(dev)
            yield enc, torch.tensor([LABELS.index(r["label"]) for r in b]).to(dev)

    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for enc, y in batches(train, True):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = model(**enc, labels=y).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / ((len(train) + a.bs - 1) // a.bs):.4f}")

    model.eval()
    preds, gold = [], []
    with torch.no_grad():
        for enc, y in batches(test, False):
            preds += model(**enc).logits.argmax(-1).cpu().tolist()
            gold += y.cpu().tolist()
    acc = sum(p == g for p, g in zip(preds, gold)) / len(gold)
    report = {"accuracy": round(acc, 4), "n_test": len(gold), "held_out_domains": meta["test_domains"], "per_class": {}}
    for i, lab in enumerate(LABELS):
        tp = sum(p == i and g == i for p, g in zip(preds, gold))
        fp = sum(p == i and g != i for p, g in zip(preds, gold))
        fn = sum(p != i and g == i for p, g in zip(preds, gold))
        pr, rc = tp / (tp + fp or 1), tp / (tp + fn or 1)
        report["per_class"][lab] = {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(2 * pr * rc / ((pr + rc) or 1), 3)}
    print(json.dumps(report, indent=1))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
