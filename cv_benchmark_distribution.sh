#!/bin/bash
# Environment setup and benchmarking orchestration

#SBATCH --account=def-penghu-ab
#SBATCH --job-name=cv_process_pipeline_distribution_benchmark
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=zian.wang@uwaterloo.ca
#SBATCH --mail-type=ALL

set -euo pipefail

module restore activefire
module load cuda
module load cudnn

# Activate Python env
source venv/bin/activate

# Configuration
BASE_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire"
BATCH_SIZE=32  # Batch size for inference (32-64 recommended for H100)

# Toggle where intermediates are stored
# Set CV_RESULT=true to keep processed results under BASE_DIR
# Set CV_RESULT=false to use temporary storage under /scratch
CV_RESULT=false

if [ "$CV_RESULT" = "true" ]; then
  PROCESS_ROOT="${BASE_DIR}"
else
  PROCESS_ROOT="/scratch/${USER}/activefire_benchmark"
fi

LOG_DIR="${BASE_DIR}/logs"
mkdir -p "${LOG_DIR}"
mkdir -p "${PROCESS_ROOT}"

echo "========================================="
echo "CV Pipeline Benchmark - Environment Info"
echo "========================================="
echo "Timestamp: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "CPUs per task: ${SLURM_CPUS_PER_TASK}"
echo "Memory: ${SLURM_MEM_PER_NODE}M"
echo "GPU Info:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits || echo "  GPU query failed"
echo ""
echo "CUDA Version: $(nvcc --version | grep release || echo 'N/A')"
echo "Python Version: $(python --version)"
echo "Process Root: ${PROCESS_ROOT}"
echo "========================================="
echo ""

# Run the Python benchmarking script
python "${BASE_DIR}/src/utils/cv_benchmark_distribution.py" \
  --base-dir "${BASE_DIR}" \
  --num-runs 2 \
  --job-id "${SLURM_JOB_ID}" \
  --node-name "${SLURMD_NODENAME}" \
  --process-root "${PROCESS_ROOT}" \
  --batch-size "${BATCH_SIZE}"