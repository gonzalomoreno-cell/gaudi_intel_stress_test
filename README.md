# Gaudi Intel stress test — Hugging Face CLM on Intel Gaudi (HPU)

Training and hyperparameter optimisation run on a **Linux node with Intel Gaudi accelerators** (Habana HPUs). Connect via VPN/SSH, use the official **Habana PyTorch Docker image**, then run the scripts in this repo.

Terminology: Intel Gaudi uses **`hl-smi`** (not `nvidia-smi`) and the Docker **`habana`** runtime. People often say "GPU"; on Gaudi the device is an **HPU**.

**Scripts in this repo**

| Script | Purpose |
|---|---|
| `scripts/train_clm.py` | Fine-tune a causal LM on an HPU |
| `scripts/hpo_clm.py` | Hyperparameter search with Optuna, runs each trial on the HPU |

---

## 1. Connect to the Gaudi node

Make sure you are on the corporate VPN, then SSH into the server:

```bash
ssh wizeline@192.168.1.11
```

Verify the HPUs are visible (requires sudo):

```bash
sudo hl-smi
```

You should see 8 × HL-225 cards, each with 96 GB of memory and 0% utilization when idle.

---

## 2. Get the repo on the server

```bash
# Option A — clone (run on the server)
git clone https://github.com/gonzalomoreno-cell/gaudi_intel_stress_test.git
cd gaudi_intel_stress_test

# Option B — copy from your Mac (run on your Mac)
scp -r /Users/<you>/gaudi_intel_stress_test wizeline@192.168.1.11:~/
```

---

## 3. Pull the Habana Docker image

The `habana_frameworks` Python package is **not installed system-wide**; it lives inside the official Habana container. Match the image version to the driver reported by `hl-smi` (driver `1.23.0` → pytorch-installer `2.9.0`).

Set short variables to avoid terminal line-wrap issues, then pull:

```bash
H=vault.habana.ai/gaudi-docker
V=1.23.0/ubuntu22.04/habanalabs
P=pytorch-installer-2.9.0:latest
```

```bash
sudo docker pull $H/$V/$P
```

The download is ~20 GB and takes a few minutes.

---

## 4. Start the container

```bash
sudo docker run -it --rm --runtime=habana -e HABANA_VISIBLE_DEVICES=all -v $HOME/gaudi_intel_stress_test:/workspace -w /workspace $H/$V/$P bash
```

You will land at a root shell inside the container (`root@<id>:/workspace#`). The repo is mounted at `/workspace`. You do **not** need sudo inside the container.

---

## 5. Install Python dependencies

Inside the container, install all dependencies including Optuna for HPO:

```bash
pip install -r requirements-gaudi.txt --quiet
```

The warning about running pip as root is expected inside Docker — ignore it.

---

## 6. Run the training

The script accepts a JSON config file to avoid long command lines that break in some SSH terminals. Build it with short echo commands (run each line separately):

```bash
echo '{"model_name_or_path":"distilgpt2",' > args.json
echo '"dataset_name":"wikitext",' >> args.json
echo '"dataset_config_name":"wikitext-2-raw-v1",' >> args.json
echo '"output_dir":"./outputs/clm-wikitext",' >> args.json
echo '"do_train":true,"do_eval":true,' >> args.json
echo '"num_train_epochs":1,"per_device_train_batch_size":4,' >> args.json
echo '"per_device_eval_batch_size":4,"bf16":true,' >> args.json
echo '"gaudi_config_name":"Habana/gpt2","use_habana":true,' >> args.json
echo '"use_lazy_mode":true,"max_train_samples":2000,' >> args.json
echo '"overwrite_output_dir":true}' >> args.json
```

```bash
python scripts/train_clm.py args.json
```

---

## 7. Hyperparameter optimisation (hpo_clm.py)

`scripts/hpo_clm.py` runs an Optuna study where **every trial executes on the HPU** via `GaudiTrainer`. When the search finishes it writes two files:

- `outputs/hpo/hpo_results.json` — best trial, eval loss, perplexity, and winning parameters
- `outputs/hpo/best_args.json` — ready to pass directly to `train_clm.py` for the final run

### Gaudi-specific design decisions

Based on the [Optimum Habana](https://github.com/huggingface/optimum-habana) documentation and Intel Gaudi fine-tuning guidelines:

| Setting | Value | Why |
|---|---|---|
| `bf16` | `true` | Native precision on HL-225; best throughput/accuracy trade-off |
| `use_lazy_mode` | `true` | HPU builds and caches graph recipes across steps, improving throughput |
| `throughput_warmup_steps` | `3` | First steps are slower due to HPU graph compilation; skip them when comparing trial speed |
| Batch sizes | `4 / 8 / 16` | Powers of 2 align with HPU tensor engine lanes |
| `use_habana` | `true` | Required to route execution to the HPU |

### Search space

| Hyperparameter | Range | Sampling |
|---|---|---|
| `learning_rate` | 1e-5 → 5e-4 | log-uniform |
| `weight_decay` | 0.0 → 0.1 | uniform |
| `warmup_ratio` | 0.0 → 0.2 | uniform |
| `num_train_epochs` | 1 → 3 | integer |
| `per_device_train_batch_size` | 4, 8, 16 | categorical |

### Run the HPO search

Inside the container (steps 4–5 above), run each line separately:

```bash
python scripts/hpo_clm.py --n_trials 6 --max_train_samples 2000
```

With more trials or a different model:

```bash
python scripts/hpo_clm.py --model_name_or_path distilgpt2 --n_trials 12 --max_train_samples 4000 --output_dir ./outputs/hpo
```

Available arguments:

```
--model_name_or_path   HF model id or local path  (default: distilgpt2)
--dataset_name         HF dataset name             (default: wikitext)
--dataset_config_name  dataset config              (default: wikitext-2-raw-v1)
--max_train_samples    samples per trial           (default: 2000)
--max_eval_samples     eval samples per trial      (default: 500)
--block_size           token sequence length       (default: 128)
--n_trials             number of Optuna trials     (default: 6)
--output_dir           where to save results       (default: ./outputs/hpo)
--gaudi_config_name    Habana/<arch> on the Hub    (default: Habana/gpt2)
--hf_token             HF token for gated models
```

### Run the best config found

After the search completes, launch a full training run with the winning hyperparameters:

```bash
python scripts/train_clm.py outputs/hpo/best_args.json
```

---

## 8. Verify the HPU is being used

Open a second terminal on the server (outside the container) and run:

```bash
watch -n 2 sudo hl-smi
```

### Signs that training or HPO is working

1. **HPU kernel messages at startup:**
   ```
   Using HPU fused kernel for apply_rotary_pos_emb
   Using HPU fused kernel for RMSNorm
   ```

2. **Device line in the logs:**
   ```
   device: hpu, mixed-precision: True
   ```

3. **Loss decreasing every 20 steps (HPO) or 10 steps (training):**
   ```
   {'loss': 3.84, 'epoch': 0.05}
   {'loss': 3.71, 'epoch': 0.10}
   ```

4. **`hl-smi` shows AIP-Util > 0% and memory > 768 MiB** on at least one card.

5. **HPO summary at the end:**
   ```
   Best eval_loss : 3.1200
   Best perplexity: 22.65
   Best hyperparameters:
     learning_rate                    2.3e-05
     per_device_train_batch_size      8
     warmup_ratio                     0.12
     weight_decay                     0.04
     num_train_epochs                 2
   ```

---

## Notes

- Driver `1.23.0` pairs with Docker image `pytorch-installer-2.9.0`. If the driver changes, update `P` accordingly. Check `hl-smi` for the current driver version.
- `sudo` is required on the host for `hl-smi` and `docker` commands. Inside the container you are already root.
- A version mismatch warning between `optimum-habana` and `habana-frameworks` is normal when the pip package and container image are minor versions apart — it does not prevent training.
- For gated models (Llama, Gemma, etc.) set `HF_TOKEN` or pass `--hf_token` to the scripts.
- For multi-card runs, prefix the command with `torchrun --nproc_per_node 8` and add `--distribution_strategy ddp` — see the [Optimum Habana distributed training docs](https://github.com/huggingface/optimum-habana).
- For Llama / Megatron-DeepSpeed / FP8 pretraining, see the [Intel Gaudi pretraining guide](https://www.intel.com/content/www/us/en/developer/platform/gaudi/develop/pre-training.html) and clone [HabanaAI/Megatron-DeepSpeed](https://github.com/HabanaAI/Megatron-DeepSpeed).
