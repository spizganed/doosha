#!/bin/sh
# Set up the AMD server (ROCm, MI300X). The AMD cloud image has PyTorch for ROCm already.
# The venv uses that PyTorch, so pip does not replace it with a CUDA build.
# The image has no ensurepip, so the venv uses the pip of the system Python.
set -e
python3 -c "import torch; assert torch.version.hip, 'no ROCm PyTorch'; print('torch', torch.__version__)"
python3 -m venv --system-site-packages --without-pip .venv
. .venv/bin/activate
python3 -m pip install -U qwen-tts soundfile
python3 -c "import torch; assert torch.version.hip, 'pip replaced the ROCm PyTorch'"
