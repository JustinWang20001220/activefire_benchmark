#!/bin/bash
#SBATCH --account=def-penghu-ab
#SBATCH --job-name=gpu_test
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=00:00:30
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=zian.wang@uwaterloo.ca
#SBATCH --mail-type=ALL

set -euo pipefail

# DON'T restore saved modules that might have wrong CUDA
module purge --force

# Load fresh CUDA/cuDNN BEFORE Python
module restore activefire
module load cuda
module load cudnn

# Now load Python
source venv/bin/activate

mkdir -p logs

# Verify GPU is visible
echo "===== nvidia-smi ====="
nvidia-smi

echo "===== CUDA_VISIBLE_DEVICES ====="
echo $CUDA_VISIBLE_DEVICES