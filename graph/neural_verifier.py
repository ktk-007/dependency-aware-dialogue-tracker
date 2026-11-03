"""Neural semantic consistency verifier powered by the fine-tuned DeBERTa-v3 cross-encoder.

Loads the checkpoint from `checkpoints/verifier` (if trained) and scores whether a candidate
decision or statement contradicts its upstream premises / dialogue context.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch

DEFAULT_CKPT = Path(__file__).parent.parent / "checkpoints" / "verifier"


@dataclass
class NeuralScore:
    contradiction_prob: float
    label: str  # "contradiction" | "consistent" | "uncertain"
    model_loaded: bool


class NeuralVerifier:
    """Lazy-loaded DeBERTa-v3 cross-encoder verifier with calibrated abstention band."""

    def __init__(
        self,
        checkpoint_dir: str | Path = DEFAULT_CKPT,
        high_threshold: float = 0.65,
        low_threshold: float = 0.35,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self._tok = None
        self._model = None
        self._device = "cpu"
        self._loaded = False
        self._tried = False

    def _ensure_loaded(self) -> bool:
        if self._tried:
            return self._loaded
        self._tried = True
        if not (self.checkpoint_dir / "config.json").exists():
            return False
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tok = AutoTokenizer.from_pretrained(str(self.checkpoint_dir))
            self._model = (
                AutoModelForSequenceClassification.from_pretrained(
                    str(self.checkpoint_dir), dtype=torch.float32
                )
                .to(self._device)
                .float()
                .eval()
            )
            self._loaded = True
        except Exception:
            self._loaded = False
        return self._loaded

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded()

    def score_pair(self, context: str, statement: str) -> NeuralScore:
        """Score a single (context, statement) pair."""
        if not self._ensure_loaded():
            return NeuralScore(0.5, "uncertain", False)
        enc = self._tok(
            [context],
            [statement],
            truncation="only_first",
            max_length=256,
            padding=True,
            return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            logits = self._model(**enc).logits
            prob = float(torch.softmax(logits.float(), dim=-1)[0, 1].item())
        if prob >= self.high_threshold:
            label = "contradiction"
        elif prob <= self.low_threshold:
            label = "consistent"
        else:
            label = "uncertain"
        return NeuralScore(round(prob, 4), label, True)

    def score_batch(self, pairs: Sequence[tuple[str, str]], batch_size: int = 32) -> list[NeuralScore]:
        """Score a batch of (context, statement) pairs."""
        if not pairs:
            return []
        if not self._ensure_loaded():
            return [NeuralScore(0.5, "uncertain", False) for _ in pairs]
        out: list[NeuralScore] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            enc = self._tok(
                [c for c, _ in chunk],
                [s for _, s in chunk],
                truncation="only_first",
                max_length=256,
                padding=True,
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                logits = self._model(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
            for prob in probs:
                if prob >= self.high_threshold:
                    label = "contradiction"
                elif prob <= self.low_threshold:
                    label = "consistent"
                else:
                    label = "uncertain"
                out.append(NeuralScore(round(float(prob), 4), label, True))
        return out


# Module-level singleton for reuse across turns
_SHARED_VERIFIER: NeuralVerifier | None = None


def get_neural_verifier(checkpoint_dir: str | Path = DEFAULT_CKPT) -> NeuralVerifier:
    global _SHARED_VERIFIER
    if _SHARED_VERIFIER is None or _SHARED_VERIFIER.checkpoint_dir != Path(checkpoint_dir):
        _SHARED_VERIFIER = NeuralVerifier(checkpoint_dir=checkpoint_dir)
    return _SHARED_VERIFIER

