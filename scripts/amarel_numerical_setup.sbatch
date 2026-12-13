#!/usr/bin/env bash
#SBATCH --job-name=cs550-setup
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=cs550-setup-%j.log
# All dependency installation and smoke computation run on this allocated node.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the dedicated CS550 project directory}"
if [[ "$PWD" == *stockvick* ]]; then echo 'Refusing to modify a Stockvick environment'; exit 1; fi
ENV_DIR="${CS550_ENV_DIR:-$PWD/.venv}"
/usr/bin/python3.12 -m venv "$ENV_DIR"
export CS550_PYTHON="$ENV_DIR/bin/python"
if [[ -n "${CS550_WHEELHOUSE:-}" ]]; then
    # Wheels may be downloaded locally and transferred; installation stays here.
    (cd "$CS550_WHEELHOUSE"; sha256sum -c SHA256SUMS)
    "$CS550_PYTHON" -m pip install --no-index --find-links "$CS550_WHEELHOUSE" -r requirements-numerical.txt
    export CS550_DEVICE=cpu
    if [[ "${CS550_INSTALL_GPU:-0}" == 1 ]]; then export CS550_DEVICE=cuda; nvidia-smi; fi
elif [[ "${CS550_INSTALL_GPU:-0}" == 1 ]]; then
    nvidia-smi
    # Tested node gpu030 has L40S GPUs and a CUDA-13-capable driver. Use
    # PyTorch's official CUDA 13 index rather than the slow generic PyPI wheel.
    "$CS550_PYTHON" -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
    export CS550_DEVICE=cuda
else
    "$CS550_PYTHON" -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
    export CS550_DEVICE=cpu
fi
if [[ -z "${CS550_WHEELHOUSE:-}" ]]; then
    "$CS550_PYTHON" -m pip install -r requirements-numerical.txt
fi
"$CS550_PYTHON" -c 'import torch,neuralop; print(torch.__version__,neuralop.__version__,torch.cuda.is_available())'
if [[ "$CS550_DEVICE" == cuda ]]; then
    "$CS550_PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
fi
export CS550_MODE=smoke
bash scripts/amarel_numerical.sbatch
