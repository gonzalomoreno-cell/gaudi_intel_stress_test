# Gaudi Intel stress test — Hugging Face CLM on Intel Gaudi (HPU)

Training runs on a **Linux node with Intel Gaudi accelerators** (Habana HPUs), not on a local macOS machine. Connect via VPN/SSH, use the official **Habana PyTorch Docker image**, then run the scripts in this repo.

Terminology: Intel Gaudi uses **`hl-smi`** (not `nvidia-smi`) and the Docker **`habana`** runtime. People often say “GPU”; on Gaudi the device is an **HPU**. For large Llama pretraining with Megatron-DeepSpeed and FP8, see the [Intel Gaudi pretraining guide](https://www.intel.com/content/www/us/en/developer/platform/gaudi/develop/pre-training.html). This repo uses **Optimum Habana** for standard Hugging Face causal language modeling.

## Connect to the Gaudi node and run a quick test

Do this on the **Linux server** where Gaudi cards are installed (after your organization grants VPN/SSH access).

1. **Reach the machine**  
   Use corporate VPN or bastion/jump host as required, then SSH (replace user and host):

   ```bash
   ssh <user>@<gaudi-hostname-or-ip>
   ```

2. **Confirm the accelerators on the host**  

   ```bash
   hl-smi
   ```

   You should see one or more Gaudi devices. If `hl-smi` is missing, drivers may not be installed or you may be expected to use only the Habana container (next steps). Optional: `habana-info` if your image provides it.

3. **Use the Habana PyTorch container** (recommended; matches PyTorch built for HPU)  
   - Install and configure the **Habana container runtime** on the host if your admin has not already (`--runtime=habana`).  
   - Log in to the registry if your team requires it (credentials from [Intel Gaudi / Habana](https://developer.habana.ai/) documentation).  
   - Pull an image whose **Gaudi software version matches** the driver on the node (`hl-smi` often shows driver info). Example paths (pick OS tag your server uses; adjust version):

   ```bash
   docker pull vault.habana.ai/gaudi-docker/1.21.0/ubuntu22.04/habanalabs/pytorch-installer-2.6.0:latest
   ```

   Start an interactive shell with the Habana runtime and all devices visible:

   ```bash
   docker run -it --rm \
     --runtime=habana \
     -e HABANA_VISIBLE_DEVICES=all \
     -v "$HOME/work":/workspace \
     -w /workspace \
     vault.habana.ai/gaudi-docker/1.21.0/ubuntu22.04/habanalabs/pytorch-installer-2.6.0:latest \
     bash
   ```

   Mount a host directory you can write to (here `$HOME/work`) and clone or copy this repo there. For multi-card runs, your site may document extra flags or `habana-docker` helpers.

4. **Install dependencies and run the smoke test** (inside the container, from the repo root):

   ```bash
   cd /workspace/gaudi_intel_stress_test   # or: git clone <url> && cd gaudi_intel_stress_test
   pip install -r requirements-gaudi.txt
   python scripts/train_clm.py \
     --model_name_or_path distilgpt2 \
     --dataset_name wikitext \
     --dataset_config_name wikitext-2-raw-v1 \
     --output_dir ./outputs/clm-wikitext \
     --do_train --do_eval \
     --num_train_epochs 1 \
     --per_device_train_batch_size 4 \
     --per_device_eval_batch_size 4 \
     --bf16 \
     --gaudi_config_name Habana/gpt2 \
     --use_habana \
     --use_lazy_mode \
     --max_train_samples 2000
   ```

   If training starts and loss updates appear, the stack and script are working. For more verbose Habana logs you can set environment variables such as `LOG_LEVEL_ALL` / `HABANA_LOGS` per Intel’s debugging documentation.

## Setup (dependencies)

```bash
git clone <your-fork-or-url>/gaudi_intel_stress_test.git
cd gaudi_intel_stress_test
pip install -r requirements-gaudi.txt
```

Align package versions with your Docker image; do not upgrade `torch` unless the Habana release notes require it.

## Example: WikiText + small GPT-style model

```bash
python scripts/train_clm.py \
  --model_name_or_path distilgpt2 \
  --dataset_name wikitext \
  --dataset_config_name wikitext-2-raw-v1 \
  --output_dir ./outputs/clm-wikitext \
  --do_train --do_eval \
  --num_train_epochs 1 \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 4 \
  --bf16 \
  --gaudi_config_name Habana/gpt2 \
  --use_habana \
  --use_lazy_mode \
  --max_train_samples 2000
```

Adjust `--gaudi_config_name` to match your architecture (see `Habana/<model>` configs on the Hub). For gated models, set `HF_TOKEN` or `huggingface-cli login`, and see `.env.example`.

## Configuration

- `configs/example.yaml` documents suggested hyperparameters (mirror them as CLI flags).
- `.env.example` lists optional environment variables.

## Advanced: Megatron-DeepSpeed pretraining

For the full Llama / Megatron-DeepSpeed / FP8 workflow from Intel’s documentation, clone [HabanaAI/Megatron-DeepSpeed](https://github.com/HabanaAI/Megatron-DeepSpeed) on the server and follow Intel’s pretraining page linked above. That path is separate from the minimal Optimum Habana script in this repository.
