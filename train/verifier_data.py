"""Loaders that turn DECODE and CI-ToD into one pair format for the neural verifier.

Unified example:  {"context": str, "statement": str, "label": 0|1, "source": str, "split": str}
  label 1 = the statement contradicts the context, label 0 = consistent.

Put raw files under data/external/ :
  data/external/CI-ToD/**/<domain>_{train,dev,test}.json   (CI-ToD repo `data` folder)
  data/external/decode/{train,valid,test}.jsonl             (see export_decode_note below)

CI-ToD: label = HI (dialogue-history inconsistency), the sub-task closest to
"a new statement conflicts with something said earlier". Context = every turn before the
final assistant utterance; statement = the final assistant utterance.

DECODE (ParlAI) is not a plain file. Export it once with ParlAI, one JSON object per line:
  {"context": ["utt1", "utt2", ...], "response": "...", "label": 0|1}
(label 1 = contradiction). Any equivalent export works; the loader reads those keys.
"""
from __future__ import annotations

import json
from pathlib import Path

EXTERNAL = Path("data/external")


def _flatten(dialogue: list[dict]) -> tuple[str, str]:
    turns = [f"{t['turn']}: {t['utterance']}" for t in dialogue]
    if len(turns) < 2:
        return "", turns[0] if turns else ""
    return " [SEP] ".join(turns[:-1]), turns[-1]


def load_citod(root: Path = EXTERNAL / "CI-ToD") -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for path in sorted(root.rglob("*.json")):
        name = path.stem  # e.g. calendar_train, weather_new_dev
        split = next((s for s in out if name.endswith("_" + s)), None)
        if split is None:
            continue
        domain = name.rsplit("_", 1)[0]
        for ex in json.loads(path.read_text(encoding="utf-8")):
            ctx, stmt = _flatten(ex["dialogue"])
            if not stmt:
                continue
            out[split].append({"context": ctx, "statement": stmt,
                               "label": int(str(ex["scenario"].get("hi", 0)) == "1"),
                               "source": f"citod:{domain}", "split": split})
    return out


def load_decode(root: Path = EXTERNAL / "decode_raw" / "decode_v0.1",
                extra_tests: bool = False) -> dict[str, list[dict]]:
    """Official DECODE v0.1 (parl.ai/downloads/decode/decode_v0.1.zip, checksum verified).

    One record per conversation. `is_contradiction` is the label; the final turn is the
    utterance being judged, all earlier turns are the context.
    extra_tests=True also returns the Human-Bot / A2T / RCT auxiliary test sets.
    """
    files = {"train": "train.jsonl", "dev": "dev.jsonl", "test": "test.jsonl"}
    if extra_tests:
        files.update({"test_human_bot": "human-bot.jsonl", "test_a2t": "a2t.jsonl",
                      "test_rct": "rct.jsonl"})
    out: dict[str, list[dict]] = {k: [] for k in files}
    for split, fname in files.items():
        p = root / fname
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ex = json.loads(line)
                turns = ex["turns"]
                if len(turns) < 2:
                    continue
                ctx = " [SEP] ".join(t["text"] for t in turns[:-1])
                out[split].append({"context": ctx, "statement": turns[-1]["text"],
                                   "label": int(bool(ex["is_contradiction"])),
                                   "source": "decode", "split": split})
    return out


def load_all(use_decode: bool = True, use_citod: bool = True) -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    parts = []
    if use_citod:
        parts.append(load_citod())
    if use_decode:
        parts.append(load_decode())
    for part in parts:
        for k in merged:
            merged[k] += part[k]
    return merged


if __name__ == "__main__":
    d = load_all()
    for k, v in d.items():
        pos = sum(e["label"] for e in v)
        print(f"{k}: {len(v)} examples, {pos} contradictions")
    if not any(d.values()):
        print("No data found. Place CI-ToD / DECODE files under data/external/ (see module docstring).")

