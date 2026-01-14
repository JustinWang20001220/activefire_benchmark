#!/bin/bash
#SBATCH --account=def-penghu-ab
#SBATCH --job-name=activefire_inference_benchmark
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=zian.wang@uwaterloo.ca
#SBATCH --mail-type=ALL
set -euo pipefail

module restore activefire
module load cuda
module load cudnn

# Now load Python
source venv/bin/activate

# Configuration
# Where the inference python script is located
SCRIPT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/src/utils/cnn"

# Input of the splitted patches for inference
INPUT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/scene_splits_benchmark_output/LC08_L1TP_046031_20200908_20200908_01_RT_patches"
OUTPUT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/inference_output"
LOG_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/logs"

# Create directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "Fire Detection Inference"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: ${SLURM_MEM_PER_NODE}M"
echo "Input directory: $INPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="
echo ""

# # Record start time
# START_TIME=$(date +%s)
# echo "Start time: $(date)"

# Change to script directory first, then run the inference script
cd "$SCRIPT_DIR"
python generate_inference_folder.py \
    -i "$INPUT_DIR" \
    -o "$OUTPUT_DIR" \
    2>&1 | tee "${LOG_DIR}/inference_${SLURM_JOB_ID}.log"

# Record end time
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "=========================================="
echo "Inference Complete"
echo "=========================================="
echo "End time: $(date)"
echo "Total elapsed time: ${ELAPSED} seconds ($(date -ud "@${ELAPSED}" '+%H:%M:%S'))"

# Count output files
OUTPUT_COUNT=$(find "$OUTPUT_DIR" -name "*.tif" -o -name "*.png" | wc -l)
echo "Total output files generated: $OUTPUT_COUNT"
echo "Full log saved to: ${LOG_DIR}/inference_${SLURM_JOB_ID}.log"