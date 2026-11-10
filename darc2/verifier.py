"""The neural verifier: DeBERTa-v3 as DARC's independent judge.

Why a verifier at all
---------------------
A language model that both *proposes* the state and *grades* its own reply marks its own homework. A small
cross-encoder trained for natural-language inference (entailment / neutral / contradiction) is a different
model, is cheap enough to run on every turn on a consumer GPU, gives calibrated probabilities, and replaces the
hand-written cue lists that are the usual source of domain-specific brittleness.

Three jobs, all behind one interface (`Verifier`):

1. acts(text, earlier)         what is the user doing with an earlier statement?
                               change of mind | correction | hesitation | firm new statement
2. relation(premise, hyp)      do two statements agree, conflict, or ignore each other?
                               used for semantic conflicts between items ("vegetarian" vs "ordered a steak")
3. reply_issues(state, reply)  does any sentence of the model's reply contradict the tracked state?

The engine stays deterministic: the verifier only supplies probabilities and the engine applies fixed
thresholds. With no verifier attached, the engine falls back to its regex cues, and the trace says which was used.

Implementations
---------------
NLIVerifier   DeBERTa NLI cross-encoder. Zero-shot out of the box (public NLI checkpoint). If you fine-tune an
              act head with train/train_acts.py, pass act_model=<dir> and job 1 uses it instead of zero-shot.
NullVerifier  returns None everywhere (regex fallback).
"""
from __future__ import annotations

import re
from typing import Optional

# hypotheses for zero-shot act classification (job 1). Plain English about *what the speaker is doing*,
# with no domain words and no values.
ACT_HYPOTHESES = {
    "correction": "The speaker says that something they said earlier was a mistake.",
    "change": "The speaker is deliberately changing a decision or value that they gave earlier.",
    "hedge": "The speaker is unsure and is only thinking aloud, not stating a firm decision.",
    "firm": "The speaker is stating something definite.",
}
DEFAULT_NLI = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text or "") if len(s.strip()) > 3]


class NullVerifier:
    name = "none"

    def acts(self, text: str, earlier: Optional[str] = None):
        return None

    def relation(self, premise: str, hypothesis: str):
        return None

    def relations(self, pairs):
        return [None for _ in pairs]


class NLIVerifier:
    name = "deberta-nli"

    def __init__(self, model: str = DEFAULT_NLI, device: Optional[str] = None, act_model: Optional[str] = None,
                 max_length: int = 256) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.model_name = model
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        self._idx = self._label_index(self.model.config.id2label)
        self.act_head = None
        if act_model:
            self.act_tok = AutoTokenizer.from_pretrained(act_model)
            self.act_head = AutoModelForSequenceClassification.from_pretrained(act_model).to(self.device).eval()
            self.act_labels = {int(i): str(l).lower() for i, l in self.act_head.config.id2label.items()}
        self.name = f"deberta-nli ({model.split('/')[-1]}{' + fine-tuned acts' if act_model else ', zero-shot acts'})"
        self.calls = 0

    @staticmethod
    def _label_index(id2label) -> dict:
        idx = {}
        for i, lab in id2label.items():
            l = str(lab).lower()
            for key in ("entail", "neutral", "contradict"):
                if key in l:
                    idx[key] = int(i)
        if len(idx) != 3:
            raise ValueError(f"{id2label} is not an NLI label set (need entailment/neutral/contradiction)")
        return idx

    # ------------------------------------------------------------ job 2: relation
    def relations(self, pairs):
        """pairs: [(premise, hypothesis)] -> [{"entailment","neutral","contradiction"}] as probabilities."""
        if not pairs:
            return []
        out = []
        for i in range(0, len(pairs), 16):
            chunk = pairs[i:i + 16]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], return_tensors="pt", padding=True,
                           truncation=True, max_length=self.max_length).to(self.device)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
            self.calls += len(chunk)
            for pr in probs:
                out.append({"entailment": pr[self._idx["entail"]], "neutral": pr[self._idx["neutral"]],
                            "contradiction": pr[self._idx["contradict"]]})
        return out

    def relation(self, premise: str, hypothesis: str):
        return self.relations([(premise, hypothesis)])[0]

    # ------------------------------------------------------------ job 1: acts
    def acts(self, text: str, earlier: Optional[str] = None):
        """Probabilities over {change, correction, hedge, firm}. Zero-shot via NLI, or the fine-tuned head."""
        if self.act_head is not None:
            enc = self.act_tok(text, earlier, return_tensors="pt", truncation=True, max_length=self.max_length).to(self.device) \
                if earlier else self.act_tok(text, return_tensors="pt", truncation=True, max_length=self.max_length).to(self.device)
            with self.torch.no_grad():
                pr = self.torch.softmax(self.act_head(**enc).logits, dim=-1)[0].cpu().tolist()
            scores = {self.act_labels[i]: p for i, p in enumerate(pr)}
            return {"source": "fine-tuned head", "scores": scores}
        premise = f'Earlier the user said: "{earlier}". Now the user says: "{text}"' if earlier else f'The user says: "{text}"'
        res = self.relations([(premise, h) for h in ACT_HYPOTHESES.values()])
        ent = {k: r["entailment"] for k, r in zip(ACT_HYPOTHESES, res)}
        total = sum(ent.values()) or 1.0
        return {"source": "zero-shot NLI", "scores": {k: v / total for k, v in ent.items()}, "entailment": ent}


# ----------------------------------------------------------------------- decisions shared by engine and tests
def decide_act(acts, tau: float = 0.5, margin: float = 0.15):
    """Turn act scores into one label, or None when the verifier is not confident (the engine then uses cues).
    Returns (label, scores)."""
    if not acts:
        return None, {}
    s = acts["scores"]
    ranked = sorted(s.items(), key=lambda kv: -kv[1])
    (top, p1), (_, p2) = ranked[0], ranked[1] if len(ranked) > 1 else (None, 0.0)
    if p1 >= tau and p1 - p2 >= margin:
        return top, s
    return None, s


def sentence_of(node) -> str:
    """A plain-English statement of what a node asserts, for NLI. Built from structure, not from domain words."""
    from .types import Kind, fmt_num
    subj = "" if node.subject in ("", "_") else f"the {node.subject}'s "
    unit = f" {node.unit}" if node.unit else ""
    if node.kind == Kind.DECISION:
        return f"The chosen {node.attribute} is {node.value}."
    if node.kind == Kind.CONSTRAINT:
        words = {"<=": "at most", "<": "less than", ">=": "at least", ">": "more than", "==": "exactly"}
        attr = (node.alias or "amount") if node.attribute.strip() == "*" else node.attribute
        return f"{subj}{attr} must be {words.get(node.comparator, node.comparator)} {fmt_num(node.bound)}{unit}.".capitalize()
    return f"{subj}{node.attribute} is {node.value}{unit}.".capitalize() if subj else f"The {node.attribute} is {node.value}{unit}."
