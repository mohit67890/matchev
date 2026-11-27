#!/usr/bin/env bash
# One-time setup of a fresh runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 pod for the Matchev fast-tier fine-tune.
# Expects /workspace/matchev-bundle.tgz (cloud/make_bundle.sh, scp'd). Env: MODEL_REPO MODEL_REV (pinned base model).
# Dependencies as in imajev's 4B run: transformers 5.17 + peft 0.21; flash-linear-attention with tilelang (the Triton
# bundled with torch 2.8 gives wrong FLA gradients on Hopper); causal-conv1d deliberately not installed (multi-process hang).
set -euo pipefail
MODEL_REPO=${MODEL_REPO:-Qwen/Qwen3.5-4B}; MODEL_REV=${MODEL_REV:-851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}
mkdir -p /workspace/matchev /workspace/out; cd /workspace/matchev
tar --no-same-owner -xzf /workspace/matchev-bundle.tgz 2>&1 | grep -v LIBARCHIVE || true; find . -name "._*" -delete
cd /workspace; python -m venv --system-site-packages venv; . venv/bin/activate
pip install -q "transformers==5.17.0" "peft==0.21.0" "accelerate==1.15.0" "flash-linear-attention==0.5.2" "tilelang==0.1.14" huggingface_hub safetensors numpy scipy > /workspace/out/pip.log 2>&1 || { tail -5 /workspace/out/pip.log; exit 1; }
pip install -q --no-deps -e /workspace/matchev >> /workspace/out/pip.log 2>&1
export HF_HOME=/root/.cache/huggingface
python -c "from huggingface_hub import snapshot_download;print(snapshot_download('$MODEL_REPO',revision='$MODEL_REV',allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','LICENSE']))" | tail -1 > /workspace/model_path
echo "model: $(cat /workspace/model_path)"; echo "commit: $(cat /workspace/matchev/cloud/COMMIT)"
python -c "import torch,transformers,peft,fla;print(torch.__version__,transformers.__version__,peft.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c; df -h /workspace | tail -1; echo BOOTSTRAP_DONE
