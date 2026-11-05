"""Batched Qwen2.5 wrapper (HF transformers). fp16 by default; optional 4-bit if bitsandbytes is present."""
from __future__ import annotations

import json
import re

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class QwenLM:
    def __init__(self, model_name: str = DEFAULT_MODEL, quant: str = "fp16", max_new_tokens: int = 96):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        try:
            self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left", local_files_only=True)
        except Exception:
            self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        kwargs = {"dtype": torch.float16}
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs = {"quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, device_map="cuda", local_files_only=True, **kwargs
            ).eval()
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cuda", **kwargs).eval()
        self.calls = 0

    def _chat(self, system: str, user: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)

    def generate(self, system: str, users: list[str], batch_size: int = 6) -> list[str]:
        order = sorted(range(len(users)), key=lambda i: len(users[i]))
        res = [""] * len(users)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tok([self._chat(system, users[i]) for i in idx], return_tensors="pt",
                           padding=True).to("cuda")
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.eos_token_id)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, t in zip(idx, texts):
                res[i] = t
            self.calls += len(idx)
            del enc, gen
        self.torch.cuda.empty_cache()
        return res


def parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        # tolerate trailing junk: cut at last closing brace progressively
        s = m.group(0)
        for j in range(len(s), 1, -1):
            if s[j - 1] == "}":
                try:
                    obj = json.loads(s[:j])
                    return obj if isinstance(obj, dict) else {}
                except Exception:
                    continue
        return {}

