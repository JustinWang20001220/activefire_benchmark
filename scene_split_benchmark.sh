#!/bin/bash
#SBATCH --account=def-penghu-ab
#SBATCH --job-name=scene_split_benchmark
#SBATCH --cpus-per-task=10
#SBATCH --mem=16000M
#SBATCH --time=0-00:05
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-user=zian.wang@uwaterloo.ca
#SBATCH --mail-type=ALL

# Benchmark script for measuring scene splitting performance
# This script tests the split_landsat_scene.sh script and records timing metrics

set -euo pipefail

module restore activefire

# Configuration
SCRIPT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/src/utils"
INPUT_TIF="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/dataset/manual_annotations/scenes/images/landsat_scenes/LC08_L1TP_046031_20200908_20200908_01_RT.TIF"
OUTPUT_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/scene_splits_benchmark_output"
LOG_DIR="${SCRIPT_DIR}/logs"

# Create directories
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LOG_DIR"

# Get input file size for reporting
FILE_SIZE=$(du -h "$INPUT_TIF" | cut -f1)
DIMENSIONS=$(gdalinfo "$INPUT_TIF" | awk '/Size is/ {print $3 "x" $4}' | tr -d ',')

echo "=========================================="
echo "Scene Splitting Performance Benchmark"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: ${SLURM_MEM_PER_NODE}M"
echo "Input file: $INPUT_TIF"
echo "File size: $FILE_SIZE"
echo "Dimensions: $DIMENSIONS"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="
echo ""

# Record start time
START_TIME=$(date +%s)
echo "Start time: $(date)"

# Run the splitting script with time measurement
time bash "${SCRIPT_DIR}/scene_split.sh" \
    -i "$INPUT_TIF" \
    -o "$OUTPUT_DIR" \
    2>&1 | tee "${LOG_DIR}/benchmark_${SLURM_JOB_ID}.log"

# Record end time
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "=========================================="
echo "Benchmark Results"
echo "=========================================="
echo "End time: $(date)"
echo "Total elapsed time: ${ELAPSED} seconds ($(date -ud "@${ELAPSED}" '+%H:%M:%S'))"

# Count output patches
PATCH_DIR=$(find "$OUTPUT_DIR" -type d -name "*_patches" | head -n 1)
if [ -d "$PATCH_DIR" ]; then
    PATCH_COUNT=$(find "$PATCH_DIR" -name "*.tif" | wc -l)
    TOTAL_PATCH_SIZE=$(du -sh "$PATCH_DIR" | cut -f1)
    echo "Number of patches created: $PATCH_COUNT"
    echo "Total patch directory size: $TOTAL_PATCH_SIZE"
    echo "Average time per patch: $(echo "scale=3; $ELAPSED / $PATCH_COUNT" | bc) seconds"
fi

echo "=========================================="
echo ""

# Optional: Clean up benchmark output to save space (comment out if you want to keep it)
# echo "Cleaning up benchmark output..."
# rm -rf "$OUTPUT_DIR"
# echo "Cleanup complete"

echo "Benchmark complete. Full log saved to: ${LOG_DIR}/benchmark_${SLURM_JOB_ID}.log"