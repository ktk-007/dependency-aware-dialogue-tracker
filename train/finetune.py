"""Fine-tuning script for Qwen2.5-1.5B with QLoRA (Unsloth or TRL).

Run on your RTX 4050 (6GB VRAM). Estimated time: 2-4 hours for 3k examples.

Usage:
  # Install deps first:
  pip install unsloth[colab-new] trl peft datasets transformers accelerate bitsandbytes

  # Then:
  python train/finetune.py --data_dir data --test_domain trip_planning --output_dir checkpoints/v1

Training strategy:
  - Input:  SYSTEM_PROMPT + compact graph text + user message
  - Output: JSON ops string
  - Train on 3 domains, test on 4th
  - QLoRA: 4-bit quantized base, LoRA rank=16, alpha=32
  - Max seq len: 512 (fits 6GB with batch=4, grad_accum=4)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# ── Training prompt template ────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a dependency-aware dialogue tracker. Read the current dependency graph and the user's message, then output ONLY a JSON object with the ops that should be applied.

Output format: {"ops": [...]}  where each op is one of:
  {"op": "ADD_ASSUMPTION", "id": "...", "label": "...", "value": ...}
  {"op": "ADD_DECISION", "id": "...", "label": "...", "value": ..., "depends_on": [...], "constraints": [...]}
  {"op": "REVISE", "id": "...", "value": ...}
  {"op": "RETRACT", "id": "..."}

If nothing changed, output {"ops": []}.
Output ONLY the JSON, nothing else."""


def make_prompt(graph_text: str, user_message: str) -> str:
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\nGraph:\n{graph_text or '(empty)'}\n\nUser: {user_message}\n"
        f"<|assistant|>\n"
    )


def load_dataset_file(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5 for dependency tracking")
    parser.add_argument("--data_dir", default="data", help="Data directory")
    parser.add_argument("--test_domain", default="trip_planning",
                        choices=["trip_planning", "event_planning", "software_project", "shopping"])
    parser.add_argument("--output_dir", default="checkpoints/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--use_unsloth", action="store_true", default=True)
    parser.add_argument("--dry_run", action="store_true", help="Just check data loading")
    args = parser.parse_args()

    split_dir = Path(args.data_dir) / f"split_test_{args.test_domain}"
    train_path = split_dir / "train.jsonl"
    test_path = split_dir / "test.jsonl"

    if not train_path.exists():
        print(f"Training data not found at {train_path}")
        print("Run: python data/generator.py first")
        return

    train_data = load_dataset_file(str(train_path))
    test_data = load_dataset_file(str(test_path))
    print(f"Train: {len(train_data)} | Test: {len(test_data)} | Test domain: {args.test_domain}")

    if args.dry_run:
        print("Dry run — showing first example:")
        ex = train_data[0]
        print(make_prompt(ex["graph_context"], ex["user_message"]))
        print("Target:", ex["target_ops"])
        return

    # ── Load model ────────────────────────────────────────────────────────────
    if args.use_unsloth:
        try:
            from unsloth import FastLanguageModel
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=args.model,
                max_seq_length=args.max_seq_len,
                dtype=None,  # auto
                load_in_4bit=True,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=args.lora_r,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"],
                lora_alpha=args.lora_alpha,
                lora_dropout=0,
                bias="none",
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
            print("Using Unsloth (fast training)")
        except ImportError:
            print("Unsloth not installed, falling back to standard PEFT")
            args.use_unsloth = False

    if not args.use_unsloth:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        import torch

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # ── Prepare dataset ────────────────────────────────────────────────────────
    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments

    def format_example(ex):
        prompt = make_prompt(ex["graph_context"], ex["user_message"])
        full = prompt + ex["target_ops"] + tokenizer.eos_token
        return {"text": full}

    train_dataset = Dataset.from_list([format_example(ex) for ex in train_data])
    eval_dataset = Dataset.from_list([format_example(ex) for ex in test_data[:200]])

    # ── Training args ─────────────────────────────────────────────────────────
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        load_best_model_at_end=True,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        report_to="none",
        optim="adamw_8bit" if args.use_unsloth else "adamw_torch",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        args=training_args,
        packing=False,
    )

    print(f"\nStarting training: {len(train_data)} examples, {args.epochs} epochs")
    trainer.train()

    # ── Save ──────────────────────────────────────────────────────────────────
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\nSaved to {args.output_dir}")

    # ── Export to GGUF (requires llama.cpp) ───────────────────────────────────
    print("\nTo export to GGUF for CPU inference:")
    print(f"  python llama.cpp/convert_hf_to_gguf.py {args.output_dir} --outfile checkpoints/model_q4.gguf --outtype q4_k_m")
    print("  ollama create dadt -f Modelfile  # create Ollama model")


if __name__ == "__main__":
    main()

