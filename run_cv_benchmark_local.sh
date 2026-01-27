#!/bin/bash
# Local environment setup and benchmarking orchestration (no Slurm required)

set -euo pipefail

# Activate Python env
source venv/bin/activate

# Configuration
BASE_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire"

# Boolean-like flag: 1=true, 0=false
CV_RESULT=${CV_RESULT:-0}  # default false; override via env if desired

if (( CV_RESULT )); then
  PROCESS_ROOT="${BASE_DIR}"
else
  PROCESS_ROOT="/tmp/${USER}/activefire_benchmark"
fi

LOG_DIR="${BASE_DIR}/logs"
mkdir -p "${LOG_DIR}"
mkdir -p "${PROCESS_ROOT}"

# Local job info
JOB_ID=$$
NODE_NAME=$(hostname)

# Print environment info
cat <<EOF
=========================================
CV Pipeline Benchmark - Local Run Info
=========================================
Timestamp: $(date '+%Y-%m-%d %H:%M:%S')
Job ID: ${JOB_ID}
Node: ${NODE_NAME}
CPUs: $(nproc)
Memory: $(awk '/MemTotal/ {print int($2/1024) " MB"}' /proc/meminfo)
GPU Info:
$(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits 2>/dev/null || echo "  GPU query failed")

CUDA Version: $(nvcc --version | grep release || echo 'N/A')
Python Version: $(python --version)
Process Root: ${PROCESS_ROOT}
=========================================
EOF

# Run the Python benchmarking script
python "${BASE_DIR}/src/utils/cv_benchmark_distribution.py" \
  --base-dir "${BASE_DIR}" \
  --num-runs 2 \
  --job-id "${JOB_ID}" \
  --node-name "${NODE_NAME}" \
  --process-root "${PROCESS_ROOT}"
