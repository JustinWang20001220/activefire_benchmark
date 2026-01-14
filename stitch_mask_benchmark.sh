#!/bin/bash
#SBATCH --account=def-penghu-ab
#SBATCH --job-name=stitch_mask
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=zian.wang@uwaterloo.ca
#SBATCH --mail-type=ALL

set -euo pipefail

module restore activefire

# Load Python environment
source venv/bin/activate

# Configuration
SCRIPT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/src/utils"
INPUT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/inference_output"
OUTPUT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/stitched_output"
LOG_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/logs"

# Create directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Stitch Mask Patches"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: ${SLURM_MEM_PER_NODE}M"
echo "Input directory: $INPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="
echo ""

# Run the stitching script
python "${SCRIPT_DIR}/stitch_mask.py" \
    -i "$INPUT_DIR" \
    -o "$OUTPUT_DIR" \
    2>&1 | tee "${LOG_DIR}/stitch_${SLURM_JOB_ID}.log"

echo ""
echo "=========================================="
echo "Stitching Job Complete"
echo "=========================================="
echo "Output saved to: $OUTPUT_DIR"
echo "Full log saved to: ${LOG_DIR}/stitch_${SLURM_JOB_ID}.log"
