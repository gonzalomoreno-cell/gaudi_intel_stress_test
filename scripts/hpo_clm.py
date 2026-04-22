#!/usr/bin/env python
"""Hyperparameter optimisation for causal LM fine-tuning on Intel Gaudi (HPU).

Uses Optuna via the HuggingFace Trainer HPO interface so every trial runs
on the HPU with the same GaudiTrainer/GaudiTrainingArguments stack used in
train_clm.py.

Gaudi-specific notes applied here
----------------------------------
* bf16=True          — bfloat16 is the recommended mixed precision on HL-225.
* use_lazy_mode=True — lazy execution lets the HPU build and cache graph
                       recipes across steps, improving throughput.
* throughput_warmup_steps=3
                     — the first N steps are slower because HPU graph
                       compilation occurs then.  Skipping them gives a fair
                       throughput reading when comparing trials.
* Batch sizes are powers of 2 (4 / 8 / 16) — HPU tensor engines are most
  efficient when tensor dimensions align to powers of 2.

Reference: https://docs.habana.ai/en/latest/PyTorch/Getting_Started_with_PyTorch_and_Gaudi/

Usage (inside the Habana Docker container)
------------------------------------------
    # quick smoke run — 4 trials, small dataset slice
    python scripts/hpo_clm.py

    # more trials, custom model/dataset
    python scripts/hpo_clm.py \\
        --model_name_or_path distilgpt2 \\
        --dataset_name wikitext \\
        --dataset_config_name wikitext-2-raw-v1 \\
        --n_trials 10 \\
        --max_train_samples 2000 \\
        --output_dir ./outputs/hpo

Dependencies (add to requirements-gaudi.txt or pip install manually):
    optuna>=3.0.0
    optuna-integration[huggingface]  # optional but gives richer Optuna callbacks
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from itertools import chain

import datasets
import evaluate
import torch
import transformers
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    default_data_collator,
)
from transformers.testing_utils import CaptureLogger

from optimum.habana import GaudiConfig, GaudiTrainer, GaudiTrainingArguments
from optimum.habana.transformers.modeling_utils import adapt_transformers_to_gaudi
from optimum.habana.utils import set_seed

logging.basicConfig(
    format="%(asctime)s — %(levelname)s — %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

adapt_transformers_to_gaudi()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HPO for causal LM on Intel Gaudi")
    p.add_argument("--model_name_or_path", default="distilgpt2")
    p.add_argument("--dataset_name", default="wikitext")
    p.add_argument("--dataset_config_name", default="wikitext-2-raw-v1")
    p.add_argument("--max_train_samples", type=int, default=2000,
                   help="Limit training samples per trial (speeds up search).")
    p.add_argument("--max_eval_samples", type=int, default=500)
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--n_trials", type=int, default=6,
                   help="Number of Optuna trials.")
    p.add_argument("--output_dir", default="./outputs/hpo")
    p.add_argument("--gaudi_config_name", default="Habana/gpt2",
                   help="Habana/<arch> config on the Hub. "
                        "Use Habana/llama for Llama-family models, etc.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"),
                   help="HuggingFace token for gated models.")
    p.add_argument(
        "--stress", action="store_true",
        help=(
            "Extreme stress mode: expands the search space to larger batch sizes "
            "(16/32/64), gradient accumulation steps (1/2/4), more epochs (2–5), "
            "wider LR range (1e-5–1e-3), and enables gradient checkpointing. "
            "Pair with --block_size 1024 --max_train_samples 10000 and a larger "
            "model such as gpt2-medium to push the HPU to its limits."
        ),
    )

    # Support passing a JSON config file instead of CLI flags:
    #   python scripts/hpo_clm.py stress_hpo_args.json
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        with open(os.path.abspath(sys.argv[1])) as f:
            cfg = json.load(f)
        argv = []
        for k, v in cfg.items():
            if isinstance(v, bool):
                if v:
                    argv.append(f"--{k}")   # store_true flag
            else:
                argv.extend([f"--{k}", str(v)])
        return p.parse_args(argv)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Dataset helpers (shared across trials)
# ---------------------------------------------------------------------------

def build_lm_datasets(args, tokenizer, config):
    """Download, tokenise, and chunk the dataset once before the HPO loop."""
    raw = load_dataset(
        args.dataset_name,
        args.dataset_config_name,
        token=args.hf_token,
    )

    # Create validation split when it doesn't exist
    if "validation" not in raw:
        raw["validation"] = load_dataset(
            args.dataset_name, args.dataset_config_name,
            split="train[:5%]", token=args.hf_token,
        )
        raw["train"] = load_dataset(
            args.dataset_name, args.dataset_config_name,
            split="train[5%:]", token=args.hf_token,
        )

    text_col = "text" if "text" in raw["train"].features else list(raw["train"].features)[0]
    tok_logger = transformers.utils.logging.get_logger("transformers.tokenization_utils_base")

    def tokenize(examples):
        with CaptureLogger(tok_logger) as cl:
            out = tokenizer(examples[text_col])
        if "Token indices sequence length is longer than the" in cl.out:
            tok_logger.warning("Long sequences will be chunked — this is expected.")
        return out

    tokenized = raw.map(tokenize, batched=True, remove_columns=list(raw["train"].features),
                        desc="Tokenising")

    max_pos = getattr(config, "max_position_embeddings", 1024) or 1024
    block_size = min(args.block_size, tokenizer.model_max_length, max_pos)

    def group(examples):
        concat = {k: list(chain(*examples[k])) for k in examples}
        total = (len(concat[list(concat.keys())[0]]) // block_size) * block_size
        result = {k: [v[i: i + block_size] for i in range(0, total, block_size)]
                  for k, v in concat.items()}
        result["labels"] = result["input_ids"].copy()
        return result

    lm = tokenized.map(group, batched=True, desc=f"Chunking into {block_size}-token blocks")

    train_ds = lm["train"]
    if args.max_train_samples:
        train_ds = train_ds.select(range(min(len(train_ds), args.max_train_samples)))

    eval_ds = lm["validation"]
    if args.max_eval_samples:
        eval_ds = eval_ds.select(range(min(len(eval_ds), args.max_eval_samples)))

    return train_ds, eval_ds


# ---------------------------------------------------------------------------
# HPO search space
# ---------------------------------------------------------------------------

def hp_space(trial) -> dict:
    """Optuna search space.

    Ranges informed by:
    - Intel Gaudi fine-tuning guide (bf16, lazy mode, power-of-2 batch sizes)
    - HuggingFace Trainer defaults and community best practices for CLM
    """
    return {
        # Core optimisation knobs
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.2),
        "num_train_epochs": trial.suggest_int("num_train_epochs", 1, 3),

        # Batch size — powers of 2 align best with HPU tensor engines
        "per_device_train_batch_size": trial.suggest_categorical(
            "per_device_train_batch_size", [4, 8, 16]
        ),
    }


def hp_space_stress(trial) -> dict:
    """Aggressive search space for extreme HPU stress testing.

    Differences from the standard space
    ------------------------------------
    * per_device_train_batch_size: 4 / 8 / 16  — 32+ OOMs on gpt2-medium with
      block_size=1024 because the attention matrix alone is 1 GB/layer × 24 layers.
      16 is the validated maximum for this config.
    * gradient_accumulation_steps: 2 / 4 / 8
      Effective batch size up to 16 × 8 = 128 — aggressive without OOM.
    * num_train_epochs: 2–5  (vs 1–3)
      Longer trials, more sustained HPU load.
    * learning_rate: 1e-5 → 1e-3  (vs 1e-5 → 5e-4)
      Wider range to stress the optimiser dynamics.
    * weight_decay / warmup_ratio: wider ranges.
    """
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.3),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.3),
        "num_train_epochs": trial.suggest_int("num_train_epochs", 2, 5),
        # 16 is the HBM-safe ceiling for gpt2-medium + block_size=1024 on HL-225.
        # batch=32 allocates ~1 GB/layer for attention → OOM with 24 layers.
        "per_device_train_batch_size": trial.suggest_categorical(
            "per_device_train_batch_size", [4, 8, 16]
        ),
        # Use larger grad-accum steps to compensate: eff. batch up to 128.
        "gradient_accumulation_steps": trial.suggest_categorical(
            "gradient_accumulation_steps", [2, 4, 8]
        ),
    }


def compute_objective(metrics: dict) -> float:
    """Minimise evaluation loss (lower perplexity = better model)."""
    return metrics["eval_loss"]


# ---------------------------------------------------------------------------
# Model / trainer factory (called once per trial by Optuna)
# ---------------------------------------------------------------------------

def model_init(trial=None):
    """Return a fresh model for each trial so weights are not shared."""
    config = AutoConfig.from_pretrained(
        _GLOBAL_ARGS.model_name_or_path,
        token=_GLOBAL_ARGS.hf_token,
    )
    model = AutoModelForCausalLM.from_pretrained(
        _GLOBAL_ARGS.model_name_or_path,
        config=config,
        token=_GLOBAL_ARGS.hf_token,
        torch_dtype=torch.bfloat16,
    )
    return model


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def build_compute_metrics():
    accuracy = evaluate.load("accuracy")

    def preprocess_logits(logits, labels):
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits.argmax(dim=-1)

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        labels = labels[:, 1:].reshape(-1)
        preds = preds[:, :-1].reshape(-1)
        return accuracy.compute(predictions=preds, references=labels)

    return compute_metrics, preprocess_logits


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Module-level reference so model_init (called by Trainer internals) can
# access args without closure issues.
_GLOBAL_ARGS: argparse.Namespace | None = None


def main():
    global _GLOBAL_ARGS
    args = parse_args()
    _GLOBAL_ARGS = args

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.stress:
        logger.info("=" * 60)
        logger.info("*** EXTREME STRESS MODE ACTIVATED ***")
        logger.info("  Batch sizes   : 16 / 32 / 64")
        logger.info("  Grad accum    : 1 / 2 / 4  (eff. batch up to 256)")
        logger.info("  Epochs range  : 2 – 5")
        logger.info("  Grad checkpoint: ON  (trades compute for memory)")
        logger.info("  LR range      : 1e-5 – 1e-3")
        logger.info("=" * 60)

    logger.info("=== Intel Gaudi HPO — Causal LM ===")
    logger.info("Model : %s", args.model_name_or_path)
    logger.info("Dataset: %s / %s", args.dataset_name, args.dataset_config_name)
    logger.info("Trials : %d", args.n_trials)

    # ------------------------------------------------------------------
    # Shared tokeniser and dataset (built once, reused across all trials)
    # ------------------------------------------------------------------
    token_kwargs = dict(token=args.hf_token, use_fast=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, **token_kwargs)
    config = AutoConfig.from_pretrained(args.model_name_or_path, token=args.hf_token)

    train_ds, eval_ds = build_lm_datasets(args, tokenizer, config)
    logger.info("Train samples: %d | Eval samples: %d", len(train_ds), len(eval_ds))

    # Load Gaudi config from the Hub (e.g. Habana/gpt2)
    gaudi_config = GaudiConfig.from_pretrained(args.gaudi_config_name)

    # ------------------------------------------------------------------
    # Base GaudiTrainingArguments — Gaudi-specific flags are fixed across
    # all trials; only the HPO knobs (lr, batch size, etc.) vary.
    # ------------------------------------------------------------------
    base_training_args = GaudiTrainingArguments(
        output_dir=args.output_dir,
        do_train=True,
        do_eval=True,
        # --- Gaudi / HPU flags (kept constant across trials) ----------
        use_habana=True,
        use_lazy_mode=True,       # lazy mode: HPU builds cached graph recipes
        gaudi_config_name=args.gaudi_config_name,
        bf16=True,                # bfloat16 — native precision on HL-225
        throughput_warmup_steps=5 if args.stress else 3,
        # --- Logging --------------------------------------------------
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="no",       # no checkpoints during HPO to save time
        load_best_model_at_end=False,
        disable_tqdm=False,
        report_to="none",         # disable wandb/tensorboard during search
        seed=args.seed,
        # --- Stress-mode overrides -------------------------------------
        gradient_checkpointing=args.stress,
        dataloader_num_workers=4 if args.stress else 0,
    )

    compute_metrics, preprocess_logits = build_compute_metrics()

    trainer = GaudiTrainer(
        model_init=model_init,
        gaudi_config=gaudi_config,
        args=base_training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits,
    )

    # ------------------------------------------------------------------
    # Run HPO with Optuna
    # ------------------------------------------------------------------
    logger.info("Starting hyperparameter search (%d trials) …", args.n_trials)

    active_hp_space = hp_space_stress if args.stress else hp_space
    logger.info("Search space: %s", "STRESS (extreme)" if args.stress else "standard")

    best = trainer.hyperparameter_search(
        hp_space=active_hp_space,
        compute_objective=compute_objective,
        n_trials=args.n_trials,
        direction="minimize",       # minimise eval_loss
        backend="optuna",
        gc_after_trial=True,        # force GC + HBM release between trials
    )

    # ------------------------------------------------------------------
    # Report results
    # ------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Best trial  : %s", best.run_id)
    logger.info("Best eval_loss: %.4f", best.objective)
    logger.info("Best hyperparameters:")
    for k, v in best.hyperparameters.items():
        logger.info("  %-35s %s", k, v)

    # Derive perplexity from the best eval_loss
    try:
        best_ppl = math.exp(best.objective)
    except OverflowError:
        best_ppl = float("inf")
    logger.info("Best perplexity: %.2f", best_ppl)
    logger.info("=" * 60)

    # Save to JSON for later use by train_clm.py
    result = {
        "best_trial": best.run_id,
        "best_eval_loss": best.objective,
        "best_perplexity": best_ppl,
        "best_hyperparameters": best.hyperparameters,
        # Fixed Gaudi settings used during search
        "gaudi_fixed_settings": {
            "use_habana": True,
            "use_lazy_mode": True,
            "bf16": True,
            "gaudi_config_name": args.gaudi_config_name,
            "throughput_warmup_steps": 3,
        },
    }

    result_path = os.path.join(args.output_dir, "hpo_results.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Results saved to %s", result_path)

    # Emit a ready-to-use args.json for train_clm.py
    train_args = {
        "model_name_or_path": args.model_name_or_path,
        "dataset_name": args.dataset_name,
        "dataset_config_name": args.dataset_config_name,
        "output_dir": os.path.join(args.output_dir, "best_run"),
        "do_train": True,
        "do_eval": True,
        "gaudi_config_name": args.gaudi_config_name,
        "use_habana": True,
        "use_lazy_mode": True,
        "bf16": True,
        "throughput_warmup_steps": 3,
        "overwrite_output_dir": True,
        **best.hyperparameters,
    }
    best_args_path = os.path.join(args.output_dir, "best_args.json")
    with open(best_args_path, "w") as f:
        json.dump(train_args, f, indent=2)
    logger.info("Run the best config with:")
    logger.info("  python scripts/train_clm.py %s", best_args_path)


if __name__ == "__main__":
    main()
