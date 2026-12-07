#!/usr/bin/env bash
# =============================================================================
# dsbench provisioning for a FRESH Ubuntu 24.04 LTS (noble) or 26.04 LTS (resolute)
# host with ONE NVIDIA GPU: L40S, A100, H100, H200, RTX 4090 or RTX 3090.
#
#   sudo bash scripts/setup_ubuntu.sh                      # driver from Ubuntu archive (recommended)
#   sudo bash scripts/setup_ubuntu.sh --driver nvidia      # driver + CUDA from NVIDIA's apt repo
#   sudo bash scripts/setup_ubuntu.sh --driver skip        # driver already installed (cloud images)
#   options: --cuda-toolkit (install nvcc; not needed for PyTorch wheels)  --ollama  --user <name>
#
# Phase 1 installs the driver and asks you to REBOOT. Run the script again after
# the reboot; phase 2 builds the Python environment as the non-root user.
# =============================================================================
set -euo pipefail

DRIVER_MODE="ubuntu"; CUDA_TOOLKIT=0; OLLAMA=0
TARGET_USER="${SUDO_USER:-$USER}"
TORCH_CUDA="${TORCH_CUDA:-cu130}"        # cu130 needs driver >= 580; use cu128 / cu126 for older drivers
PY_VER="${PY_VER:-3.12}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --driver) DRIVER_MODE="$2"; shift 2;;
    --cuda-toolkit) CUDA_TOOLKIT=1; shift;;
    --ollama) OLLAMA=1; shift;;
    --user) TARGET_USER="$2"; shift 2;;
    *) echo "unknown option $1"; exit 1;;
  esac
done

[[ $EUID -eq 0 ]] || { echo "run with sudo"; exit 1; }
. /etc/os-release
DISTRO="ubuntu${VERSION_ID/./}"            # ubuntu2404 | ubuntu2604
echo ">> Ubuntu ${VERSION_ID} (${VERSION_CODENAME}) detected; NVIDIA repo id ${DISTRO}"
case "$VERSION_ID" in 24.04|26.04) ;; *) echo "WARNING: tested on 24.04 / 26.04 only";; esac
export DEBIAN_FRONTEND=noninteractive

# ----------------------------------------------------------------------------- 1. system packages
apt-get update
apt-get install -y --no-install-recommends \
  build-essential pkg-config git git-lfs curl wget ca-certificates gnupg software-properties-common \
  python3 python3-dev python3-venv python3-pip \
  linux-headers-"$(uname -r)" dkms ubuntu-drivers-common pciutils mokutil \
  ffmpeg libsndfile1 libgomp1 libffi-dev \
  libpango-1.0-0 libpangoft2-1.0-0 fontconfig fonts-dejavu-core
# names that vary between releases: install individually so one rename never aborts the run
for pkg in libharfbuzz-subset0 libharfbuzz0b libjpeg-turbo8 libopenjp2-7 \
           fonts-noto-core fonts-noto-ui-core fonts-noto-mono fonts-inter; do
  apt-get install -y --no-install-recommends "$pkg" >/dev/null 2>&1 || echo "   (optional package $pkg not available - skipped)"
done
# fonts-noto-core carries Devanagari, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi, Odia… so Indic text renders in PDFs
fc-cache -f >/dev/null || true
git lfs install --system

# ----------------------------------------------------------------------------- 2. NVIDIA driver
have_driver() { command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; }
NEED_REBOOT=0
if have_driver; then
  echo ">> NVIDIA driver already working:"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
elif [[ "$DRIVER_MODE" == "ubuntu" ]]; then
  echo ">> Installing the recommended *compute* driver from the Ubuntu archive"
  ubuntu-drivers list --gpgpu || true
  # --gpgpu selects the headless/server flavour (nvidia-driver-XXX-server[-open]) ideal for L40S/A100/H100/H200;
  # it is equally fine for RTX 3090/4090 compute boxes. Open kernel modules are used on Turing+ GPUs.
  ubuntu-drivers install --gpgpu
  apt-get install -y nvidia-utils-"$(dpkg -l | awk '/nvidia-driver-[0-9]+/{print $2}' | grep -oE '[0-9]+(-server)?' | head -1)" 2>/dev/null || true
  NEED_REBOOT=1
elif [[ "$DRIVER_MODE" == "nvidia" ]]; then
  echo ">> Installing driver from NVIDIA's CUDA apt repository (${DISTRO})"
  wget -qO /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${DISTRO}/x86_64/cuda-keyring_1.1-1_all.deb"
  dpkg -i /tmp/cuda-keyring.deb && apt-get update
  # nvidia-open = open GPU kernel modules (recommended by NVIDIA for Turing and newer: all supported cards)
  apt-get install -y nvidia-open || apt-get install -y cuda-drivers
  NEED_REBOOT=1
else
  echo ">> Skipping driver installation (--driver skip)"
fi

# SXM boards with NVSwitch (HGX H100/H200/A100 8-GPU baseboards) need Fabric Manager even when you use one GPU.
if lspci | grep -qi "nvswitch\|bridge: nvidia"; then
  echo ">> NVSwitch detected: installing nvidia-fabricmanager matching the driver branch"
  BR=$(dpkg -l | awk '/nvidia-driver-[0-9]+/{print $2}' | grep -oE '[0-9]+' | head -1)
  apt-get install -y "nvidia-fabricmanager-${BR}" || apt-get install -y nvidia-fabricmanager || true
  systemctl enable nvidia-fabricmanager || true
fi

if [[ $CUDA_TOOLKIT -eq 1 ]]; then
  # Not required for dsbench (PyTorch wheels ship their CUDA runtime); useful for compiling extensions (flash-attn, etc.)
  if [[ ! -f /etc/apt/sources.list.d/cuda-${DISTRO}-x86_64.list ]] && ! ls /etc/apt/sources.list.d/ | grep -q cuda; then
    wget -qO /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/${DISTRO}/x86_64/cuda-keyring_1.1-1_all.deb"
    dpkg -i /tmp/cuda-keyring.deb && apt-get update
  fi
  apt-get install -y cuda-toolkit
  echo 'export PATH=/usr/local/cuda/bin:$PATH; export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}' > /etc/profile.d/cuda.sh
fi

if [[ $NEED_REBOOT -eq 1 ]]; then
  if mokutil --sb-state 2>/dev/null | grep -q enabled; then
    echo "!! Secure Boot is enabled: you will be asked to enroll a MOK key at the next boot (blue screen) -> choose 'Enroll MOK'."
  fi
  echo ">> Driver installed. REBOOT now (sudo reboot) and re-run this script to finish phase 2."
  exit 0
fi

# ----------------------------------------------------------------------------- 3. GPU tuning
if have_driver; then
  nvidia-smi -pm 1 || true                               # persistence mode: avoids re-init latency between runs
  systemctl enable --now nvidia-persistenced 2>/dev/null || true
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
fi

# ----------------------------------------------------------------------------- 4. Python env (as the user)
sudo -u "$TARGET_USER" -H bash -s <<EOS
set -euo pipefail
cd "$REPO_DIR"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="\$HOME/.local/bin:\$PATH"
uv venv --python ${PY_VER} .venv
. .venv/bin/activate
uv pip install --upgrade pip setuptools wheel
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/${TORCH_CUDA}
uv pip install -e ".[all]"
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(p.name, round(p.total_memory / 2**30, 1), "GiB", "bf16", torch.cuda.is_bf16_supported())
PY
dsbench env
EOS

# ----------------------------------------------------------------------------- 5. optional local LLM judge
if [[ $OLLAMA -eq 1 ]]; then
  curl -fsSL https://ollama.com/install.sh | sh
  systemctl enable --now ollama || true
  echo ">> Pull a judge model sized for your GPU, e.g.: ollama pull qwen2.5:14b-instruct  (see docs/SETUP.md table)"
fi

echo ">> Done. Activate with:  source $REPO_DIR/.venv/bin/activate"
echo ">> Optional: huggingface-cli login (or 'hf auth login'), then 'dsbench prefetch' to cache all models."
