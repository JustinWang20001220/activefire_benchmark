#!/bin/bash
# Combined pipeline: split scene -> run inference -> stitch mask
# Aggregates outputs under CV_process_<job_id>

#SBATCH --account=def-penghu-ab
#SBATCH --job-name=cv_process_pipeline
#SBATCH --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16000M
#SBATCH --time=00:05:00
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

# ---------------------
# Configuration
# ---------------------
BASE_DIR="/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire"
UTILS_DIR="${BASE_DIR}/src/utils"
CNN_DIR="${BASE_DIR}/src/utils/cnn"
LOG_DIR="${BASE_DIR}/logs"

# Input scene (GeoTIFF) to process
INPUT_SCENE="${BASE_DIR}/dataset/manual_annotations/scenes/images/landsat_scenes/LC08_L1TP_046031_20200908_20200908_01_RT.TIF"

# Process aggregation directory, tied to job id
PROCESS_DIR="${BASE_DIR}/CV_process_${SLURM_JOB_ID}"

mkdir -p "${PROCESS_DIR}" "${LOG_DIR}"

SCENE_BASENAME=$(basename "${INPUT_SCENE}")
FILENAME="${SCENE_BASENAME%.*}"

echo "=========================================="
echo "CV Process Pipeline"
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"
echo "Memory: ${SLURM_MEM_PER_NODE}M"
echo "Input scene: ${INPUT_SCENE}"
echo "Process dir: ${PROCESS_DIR}"
echo "=========================================="
echo ""

# ---------------------
# 1) Split scene into 256x256 patches
# ---------------------
echo "[1/3] Splitting scene into patches..."
bash_start_ts=$(date +%s)
bash "${UTILS_DIR}/scene_split.sh" \
  -i "${INPUT_SCENE}" \
  -o "${PROCESS_DIR}" \
  2>&1 | tee "${LOG_DIR}/scene_split_${SLURM_JOB_ID}.log"
bash_end_ts=$(date +%s)
SPLIT_TIME_SEC=$((bash_end_ts - bash_start_ts))

PATCH_DIR="${PROCESS_DIR}/${FILENAME}_patches"
if [[ ! -d "${PATCH_DIR}" ]]; then
  echo "ERROR: Expected patches directory not found: ${PATCH_DIR}" >&2
  exit 1
fi

PATCH_COUNT=$(find "${PATCH_DIR}" -type f -name "*.tif" | wc -l)
echo "Patches created: ${PATCH_COUNT} in ${PATCH_DIR}"
echo ""

# ---------------------
# 2) Run inference over patches
# ---------------------
echo "[2/3] Running inference over patches..."
INFER_OUT_DIR="${PROCESS_DIR}/inference_output"
mkdir -p "${INFER_OUT_DIR}"

pushd "${CNN_DIR}" >/dev/null
infer_start_ts=$(date +%s)
python generate_inference_folder.py \
  -i "${PATCH_DIR}" \
  -o "${INFER_OUT_DIR}" \
  2>&1 | tee "${LOG_DIR}/inference_${SLURM_JOB_ID}.log"
infer_end_ts=$(date +%s)
INFER_TIME_SEC=$((infer_end_ts - infer_start_ts))
popd >/dev/null

INFER_COUNT=$(find "${INFER_OUT_DIR}" -type f \( -name "*.tif" -o -name "*.png" \) | wc -l)
echo "Inference outputs: ${INFER_COUNT} in ${INFER_OUT_DIR}"
echo ""

# ---------------------
# 3) Stitch inference masks back into full image
# ---------------------
echo "[3/3] Stitching masks back into full image..."
stitch_start_ts=$(date +%s)
python "${UTILS_DIR}/stitch_mask.py" \
  -i "${INFER_OUT_DIR}" \
  -o "${PROCESS_DIR}" \
  2>&1 | tee "${LOG_DIR}/stitch_${SLURM_JOB_ID}.log"
stitch_end_ts=$(date +%s)
STITCH_TIME_SEC=$((stitch_end_ts - stitch_start_ts))

FINAL_MASK_PATH="${PROCESS_DIR}/${FILENAME}_stitched.tif"
if [[ -f "${FINAL_MASK_PATH}" ]]; then
  echo "Final stitched mask: ${FINAL_MASK_PATH}"
else
  echo "WARNING: Final stitched mask not found at ${FINAL_MASK_PATH}" >&2
fi

echo ""
echo "=========================================="
echo "Pipeline Complete"
echo "=========================================="
echo "Process directory: ${PROCESS_DIR}"
echo "Patches: ${PATCH_DIR}"
echo "Inference outputs: ${INFER_OUT_DIR}"
echo "Stitched mask: ${FINAL_MASK_PATH}"
echo "Split time: ${SPLIT_TIME_SEC}s"
echo "Inference time: ${INFER_TIME_SEC}s"
echo "Stitch time: ${STITCH_TIME_SEC}s"
echo "Logs: ${LOG_DIR} (scene_split/inference/stitch)"
echo "=========================================="
