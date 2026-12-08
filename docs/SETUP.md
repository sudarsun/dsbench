# Provisioning a fresh Ubuntu 24.04 / 26.04 GPU machine for dsbench

These steps cover a single **L40S, A100, H100, H200, RTX 4090 or RTX 3090**. The automated path is
`scripts/setup_ubuntu.sh`; this guide explains each step so you can run them by hand or adapt them.

```bash
git clone <your-repo>/dsbench && cd dsbench
sudo bash scripts/setup_ubuntu.sh            # phase 1: packages + driver  -> reboot
sudo reboot
sudo bash scripts/setup_ubuntu.sh            # phase 2: GPU tuning + Python env
source .venv/bin/activate && dsbench env
```

## 1. System packages

```bash
sudo apt update && sudo apt -y upgrade
sudo apt install -y build-essential pkg-config git git-lfs curl wget ca-certificates \
  python3 python3-dev python3-venv linux-headers-$(uname -r) dkms ubuntu-drivers-common mokutil \
  ffmpeg libsndfile1 libgomp1 libffi-dev \
  libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0 fontconfig \
  fonts-dejavu-core fonts-noto-core fonts-noto-ui-core fonts-inter
git lfs install
```

* `libpango*` and `libharfbuzz-subset0` are WeasyPrint's PDF renderer dependencies.
* `fonts-noto-core` includes the Devanagari, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi and Odia faces, so Indic text renders correctly in the PDFs. `fonts-inter` provides the report's UI font; DejaVu is the fallback.
* `ffmpeg` and `libsndfile1` let the tool decode audio (wav/flac/mp3/m4a).

## 2. NVIDIA driver

All six cards (Ampere, Ada, Hopper) are supported by NVIDIA's **open kernel modules**, which NVIDIA recommends for Turing and newer GPUs.

**Option A — Ubuntu archive (recommended, signed for Secure Boot):**
```bash
sudo ubuntu-drivers list --gpgpu          # shows e.g. nvidia-driver-580-server-open
sudo ubuntu-drivers install --gpgpu       # headless compute driver
sudo apt install -y nvidia-utils-580-server   # match the branch installed above; provides nvidia-smi
sudo reboot
```

**Option B — NVIDIA CUDA apt repository (newest branches):**
```bash
distro=$(. /etc/os-release && echo "ubuntu${VERSION_ID/./}")    # ubuntu2404 | ubuntu2604
wget https://developer.download.nvidia.com/compute/cuda/repos/${distro}/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt update
sudo apt install -y nvidia-open           # if the meta-package is missing on your release: sudo apt install -y cuda-drivers
sudo reboot
```

**Secure Boot:** DKMS-built modules must be signed. After installing you will be prompted for a password; at the next boot choose *Enroll MOK* and enter it. (Archive packages from Option A are pre-signed.)

**HGX / SXM boards with NVSwitch** (multi-GPU H100/H200/A100 baseboards) need Fabric Manager even when you use only one GPU:
`sudo apt install -y nvidia-fabricmanager-<branch> && sudo systemctl enable --now nvidia-fabricmanager`. PCIe cards do not need it.

**Verify and tune:**
```bash
nvidia-smi                       # driver version, CUDA version, GPU name & memory
sudo nvidia-smi -pm 1            # persistence mode (faster start-up between runs)
sudo systemctl enable --now nvidia-persistenced
```

## 3. CUDA

PyTorch wheels **bundle the CUDA runtime, cuBLAS and cuDNN**, so the CUDA Toolkit is *not* required to run dsbench. Install it only if you compile extensions (e.g. flash-attn):

```bash
# NVIDIA repo (after step 2, option B keyring):
sudo apt install -y cuda-toolkit
# Ubuntu 26.04 also ships cuda-toolkit in multiverse:  sudo apt install -y cuda-toolkit
echo 'export PATH=/usr/local/cuda/bin:$PATH' | sudo tee /etc/profile.d/cuda.sh
nvcc --version
```

Pick the PyTorch wheel to match your **driver** (`nvidia-smi` top right, "CUDA Version"):

| Driver branch | PyTorch index |
|---|---|
| ≥ 580 | `https://download.pytorch.org/whl/cu130` (default) |
| 570–579 | `…/whl/cu128` |
| 560–569 | `…/whl/cu126` |

## 4. Python environment

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && exec $SHELL     # fast resolver/installer
uv venv --python 3.12 .venv && source .venv/bin/activate          # 3.12 avoids bleeding-edge wheel gaps on 26.04
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install -e ".[all]"        # gpu + lang + audio + sources extras
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
dsbench env
```

Plain `python3 -m venv .venv && pip install …` works too.

Extras: `gpu` (transformers, accelerate…), `lang` (lingua, fastText), `audio` (librosa), `sources` (aikosh, kagglehub, s3fs, gcsfs, fastavro, py7zr), `pii` (presidio).

## 5. Credentials & model cache

```bash
export HF_HOME=/data/hf-cache          # put the model/dataset cache on a large disk
hf auth login                          # or: export HF_TOKEN=hf_...   (needed for gated models e.g. Llama Guard)
export AIKOSH_API_KEY=...              # AIKosh portal -> profile -> API key
export KAGGLE_USERNAME=... KAGGLE_KEY=...
export OPENAI_API_KEY=... ANTHROPIC_API_KEY=... GEMINI_API_KEY=...   # only for the providers you use
dsbench prefetch -c configs/default.yaml   # download all models once (also for air-gapped runs)
```

For fully offline runs after prefetching: `export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

## 6. Optional: local LLM judge / report writer

**Ollama**
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:14b-instruct
dsbench run ... --judge-provider ollama --judge-model qwen2.5:14b-instruct
```
**LM Studio** (headless): install LM Studio, then `lms server start` (OpenAI-compatible on `:1234`). Load a model and run with
`--judge-provider lmstudio --judge-model <loaded-model-id>`.

dsbench never routes `localhost` LLM traffic through HTTP proxies.

### Sharing one GPU between dsbench and a local judge

The judge lane runs concurrently with the GPU metric lane. When the judge model is on the same card, cap dsbench's share of memory:

| GPU (memory) | Suggested local judge | `gpu.memory_fraction` | Notes |
|---|---|---|---|
| RTX 3090 / 4090 (24 GB) | 7–8B Q4 (e.g. `qwen2.5:7b-instruct`) | 0.55 | or use an API judge and keep 0.95 |
| L40S (48 GB) | 14B Q4/Q8 | 0.60 | |
| A100 / H100 (80 GB) | 32B Q4 or 14B FP16 | 0.65 | |
| H200 (141 GB) | 70B Q4 | 0.55 | |

Alternatively run the metrics first with `--judge false`, then the judge-only pass with `--include judge`.

## 7. Using the GPU fully

dsbench is tuned for one large GPU:

* **Batch sizes** start from a per-card profile scaled by memory (24 GB baseline) and **grow automatically** while peak memory stays under `gpu.target_memory_utilization`. On CUDA OOM the batch halves and the chunk is retried. Learned sizes are reused.
* **bf16 autocast** on all supported cards (Ampere, Ada, Hopper), TF32 matmuls, cuDNN autotuning, length-sorted batching (less padding), pinned memory and non-blocking copies.
* **CPU prefetch:** tokenisation and image decoding for the next batches run on worker threads while the GPU computes.
* **Three concurrent lanes:** the GPU lane (models), the CPU lane (statistics, MinHash, rules) and the judge lane (HTTP) run in parallel. Shared artefacts (embeddings, kNN graph, proxy-model predictions) are computed once and reused.
* After **every** metric its models are unloaded, the CUDA cache is emptied and host memory is returned to the OS, so long runs don't accumulate memory. OOMs are retried with halved batches and never crash the run (see README, *Run folders, resume & OOM recovery*).
* Optional `--compile` applies `torch.compile` to encoder models. `--batch-size encoder_large=1024` overrides a batch size.
* NVML samples utilisation, memory, power and temperature every 0.5 s. The detailed report shows **per-subtask time, average/peak GPU utilisation and peak memory**.

To raise throughput further, raise `sampling.max_rows` (more work per model load), and use `models.embedding: BAAI/bge-m3` with `models.max_text_tokens: 512–1024` on 80–141 GB cards.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `nvidia-smi` shows "No devices were found" | Secure Boot MOK not enrolled; or Fabric Manager not running on HGX |
| `torch.cuda.is_available() == False` | Driver older than the wheel's CUDA → use `cu128` / `cu126` index |
| WeasyPrint error about Pango | `sudo apt install libpango-1.0-0 libpangoft2-1.0-0 libharfbuzz-subset0` |
| Indic text shows boxes in the PDF | `sudo apt install fonts-noto-core && fc-cache -f` |
| Model download 401/403 | Accept the model licence on Hugging Face and `hf auth login` |
| `trust_remote_code` errors | Datasets/models with custom code need `--trust-remote-code true` (review the code first) |
| Ollama / LM Studio unreachable | `curl localhost:11434/api/tags` / `curl localhost:1234/v1/models` |
| A metric ends as `⚠ oom` | The run still completes. Free the GPU (e.g. stop a local judge) or shrink batches, then `dsbench run <same options> --resume <run-dir> -b encoder_large=16` to compute only the missing metrics |
| `Refusing to resume … configuration changed` | You changed a setting that alters results (listed in the message). Drop `--resume` to start a separate run folder |
| Run killed / machine rebooted mid-run | `dsbench run <same options> -U`; finished metrics are reused from `checkpoints/` |
