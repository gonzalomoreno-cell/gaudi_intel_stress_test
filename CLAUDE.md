# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Purpose

Fine-tune causal language models (CLM) on Intel Gaudi HPU accelerators. Provides two scripts: standard training and Optuna-based hyperparameter optimization (HPO), both using the `optimum-habana` framework.

**Target hardware**: Intel Gaudi HL-225 HPUs (not GPUs). The code cannot run on CPU/GPU—it requires the Habana Docker container.

## Environment Setup

All work happens **inside the Habana Docker container** on the Gaudi server (`192.168.1.11`). The `optimum-habana` package is not installable outside of it.

```bash
# Pull and start the container (run on the server, outside container)
H=vault.habana.ai/gaudi-docker
sudo docker run -it --rm --runtime=habana -e HABANA_VISIBLE_DEVICES=all \
  -v $HOME/gaudi_intel_stress_test:/workspace -w /workspace \
  $H/1.23.0/ubuntu22.04/habanalabs/pytorch-installer-2.9.0:latest bash

# Install dependencies (inside container)
pip install -r requirements-gaudi.txt --quiet
```

Set `HF_TOKEN` in `.env` (copy from `.env.example`) for gated models like Llama or Gemma.

## Key Commands

**Training:**
```bash
# Recommended: pass a JSON config file (stable over SSH)
python scripts/train_clm.py args.json

# Or use CLI flags directly
python scripts/train_clm.py --model_name_or_path distilgpt2 \
  --dataset_name wikitext --dataset_config_name wikitext-2-raw-v1 \
  --do_train --do_eval --num_train_epochs 1 \
  --output_dir ./outputs/clm-run
```

**Hyperparameter optimization (runs multiple HPU trials via Optuna):**
```bash
python scripts/hpo_clm.py                        # 6 trials, 2000 samples (default)
python scripts/hpo_clm.py --n_trials 12 --max_train_samples 4000

# After HPO, use the winning config for a full training run
python scripts/train_clm.py outputs/hpo/best_args.json
```

**Monitor HPU utilization (second terminal on the server):**
```bash
watch -n 2 sudo hl-smi
```

**Multi-card distributed training:**
```bash
torchrun --nproc_per_node 8 scripts/train_clm.py args.json \
  --distribution_strategy ddp
```

## Architecture

### `scripts/train_clm.py`
Parses three dataclass argument groups: `ModelArguments`, `DataTrainingArguments`, and `GaudiTrainingArguments`. Tokenizes the dataset once into fixed `block_size` chunks, then passes to `GaudiTrainer` for HPU-optimized training. Outputs model checkpoints and `eval_results.json` with loss/perplexity.

### `scripts/hpo_clm.py`
Tokenizes the dataset once upfront (shared across all trials). For each Optuna trial, samples from the search space, instantiates a fresh model, runs `GaudiTrainer`, and reports eval loss back to Optuna. After all trials, writes `outputs/hpo/hpo_results.json` (best params + metrics) and `outputs/hpo/best_args.json` (ready for `train_clm.py`).

**HPO search space**: `learning_rate` (1e-5→5e-4 log), `weight_decay` (0→0.1), `warmup_ratio` (0→0.2), `num_train_epochs` (1–3), `per_device_train_batch_size` ({4, 8, 16}).

### Gaudi-specific settings (fixed across all runs)
- `bf16=True` — bfloat16 is the native mixed-precision on HL-225
- `use_habana=True` — routes execution to HPU
- `use_lazy_mode=True` — HPU caches compiled graph recipes across steps for throughput
- `throughput_warmup_steps=3` — first steps are slower due to graph compilation; excluded from metrics
- Batch sizes as powers of 2 — aligns with HPU tensor engine lanes

### `configs/example.yaml`
Reference config file showing all available parameters. Not loaded automatically; useful as a template for building `args.json` files.

## Success Indicators

Training is working correctly when:
- Startup logs show HPU fused kernel messages and `device: hpu, mixed-precision: True`
- Loss decreases every 10–20 steps
- `hl-smi` shows AIP-Util > 0% and memory usage > 768 MiB on at least one card

## Constraints

- **Docker-only**: code does not run outside the Habana container; no macOS/generic Linux support
- **Driver pairing**: driver version 1.23.0 pairs with PyTorch image 2.9.0; verify with `hl-smi` if the driver changes
- **Gated models**: pass `--hf_token` CLI arg or set `HF_TOKEN` env var for Llama, Gemma, etc.
- Minor version mismatches between the `optimum-habana` pip package and the container image are harmless
