import numpy as np
import os
import re
import rasterio
import argparse
import time

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Stitch inference patches back into full images')
parser.add_argument('-i', '--input', required=True, help='Input directory containing patches')
parser.add_argument('-o', '--output', required=True, help='Output directory for stitched images')

args = parser.parse_args()

INPUT_DIR = args.input
OUTPUT_DIR = args.output
PATCH_SIZE = 256

os.makedirs(OUTPUT_DIR, exist_ok=True)

patches = {}
profile = None

for fname in os.listdir(INPUT_DIR):
    if not fname.lower().endswith(('.tif', '.tiff')):
        continue
    m = re.search(r'_(\d+)_(\d+)\.tif[f]?$', fname, re.IGNORECASE)
    if not m:
        continue
    row = int(m.group(1)) - 1
    col = int(m.group(2)) - 1
    base = fname[:m.start()]

    with rasterio.open(os.path.join(INPUT_DIR, fname)) as ds:
        img = ds.read(1)
        if profile is None:
            profile = ds.profile
            profile.update(count=1, dtype=img.dtype, compress='lzw')
    patches.setdefault(base, {})[(row, col)] = img
    print(f'Loaded: {fname} at ({row},{col})')

print('\nStitching patches...')

# record stitching start time
stitch_start = time.time()

for base, coords in patches.items():
    max_row = max(r for r, _ in coords)
    max_col = max(c for _, c in coords)
    height = (max_row + 1) * PATCH_SIZE
    width = (max_col + 1) * PATCH_SIZE

    stitched = np.zeros((height, width), dtype=next(iter(coords.values())).dtype)
    for (r, c), img in coords.items():
        stitched[r*PATCH_SIZE:(r+1)*PATCH_SIZE, c*PATCH_SIZE:(c+1)*PATCH_SIZE] = img

    out_path = os.path.join(OUTPUT_DIR, f'{base}_stitched.tif')
    prof = profile.copy()
    prof.update(height=height, width=width)  # transform not inferred from filenames
    with rasterio.open(out_path, 'w', **prof) as dst:
        dst.write(stitched, 1)
    print(f'Saved stitched TIFF: {out_path} ({height}x{width})')

stitch_end = time.time()
stitch_time = stitch_end - stitch_start

print('\n========== Stitching Summary ==========')
print(f'Stitching time: {stitch_time:.2f} seconds')
print('Done!')