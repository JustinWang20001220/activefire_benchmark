#!/bin/bash
# Splits a GeoTIFF scene into 256x256 tiles, discarding any leftover edge pixels.
# Usage: ./scene_split.sh -i <input_tif_file> -o <output_directory>
# - Input: a .tif scene (must be at least 256x256).
# - Output: tiles are written to <output_directory>/<scene_name>_patches/
#   with names <scene_name>_<row>_<col>.tif, all exactly 256x256 pixels.
#   Any non-divisible edge pixels are discarded via a pre-crop.

set -euo pipefail  # Exit on error, unset vars are errors, and pipe fails bubble up

usage() {
    # Print a short help message when flags are missing or -h is provided
    echo "Usage: $0 -i <input_tif_file> -o <output_directory>"
    exit 1
}

# Parse flags -i (input) and -o (output). -h shows help.
while getopts "i:o:h" opt; do
    case $opt in
        i) INPUT_FILE="$OPTARG" ;;  # Store path to the input .tif
        o) OUTPUT_DIR="$OPTARG" ;;  # Store path to the output directory
        h) usage ;;                 # Show usage and exit
        *) usage ;;                 # Any other flag -> show usage
    esac
done

# If either required flag is empty, show usage.
[ -z "${INPUT_FILE:-}" ] || [ -z "${OUTPUT_DIR:-}" ] && usage
# Ensure the input file actually exists.
[ -f "$INPUT_FILE" ] || { echo "Input not found: $INPUT_FILE"; exit 1; }

# Derive a base name (without extension) for naming the patch folder and tiles.
FILENAME=$(basename "$INPUT_FILE" | sed 's/\.[^.]*$//')
PATCH_DIR="$OUTPUT_DIR/${FILENAME}_patches"
mkdir -p "$PATCH_DIR"  # Create the output folder if it doesn’t exist.

echo "Processing: $INPUT_FILE"
echo "Output directory: $PATCH_DIR"
echo "Patch size: 256x256"

# ------------------------------------------------------------------
# 1) Read raster dimensions, then compute the largest width/height
#    divisible by 256. Anything beyond that is discarded.
# ------------------------------------------------------------------
read WIDTH HEIGHT < <(gdalinfo "$INPUT_FILE" | awk '/Size is/ {gsub(",",""); print $3, $4}')
TRIM_WIDTH=$(( (WIDTH / 256) * 256 ))
TRIM_HEIGHT=$(( (HEIGHT / 256) * 256 ))
if [ "$TRIM_WIDTH" -eq 0 ] || [ "$TRIM_HEIGHT" -eq 0 ]; then
    echo "Error: Image is smaller than 256x256."
    exit 1
fi

# If trimming is needed, create a temporary cropped file; otherwise use the original.
TEMP_FILE="$PATCH_DIR/${FILENAME}_trimmed.tif"
CLEANUP_TEMP=false
if [ "$TRIM_WIDTH" -ne "$WIDTH" ] || [ "$TRIM_HEIGHT" -ne "$HEIGHT" ]; then
    echo "Cropping to $TRIM_WIDTH x $TRIM_HEIGHT to drop edge leftovers..."
    # -srcwin 0 0 width height keeps the upper-left part of the image at that size.
    gdal_translate -quiet -srcwin 0 0 "$TRIM_WIDTH" "$TRIM_HEIGHT" "$INPUT_FILE" "$TEMP_FILE"
    INPUT_FOR_TILING="$TEMP_FILE"
    CLEANUP_TEMP=true
else
    INPUT_FOR_TILING="$INPUT_FILE"
fi

# Clean up the temporary cropped file (if created) on exit.
cleanup() {
    if $CLEANUP_TEMP && [ -f "$TEMP_FILE" ]; then
        rm -f "$TEMP_FILE"
    fi
}
trap cleanup EXIT

# ------------------------------------------------------------------
# 2) Tile the (possibly cropped) raster into 256x256 patches.
#    gdal_retile will output files named <base>_1_1.tif, etc.
# ------------------------------------------------------------------
gdal_retile.py -v -co COMPRESS=NONE -ps 256 256 -targetDir "$PATCH_DIR" "$INPUT_FOR_TILING"

echo "Patching complete! Patches saved in: $PATCH_DIR"