from pathlib import Path
import rasterio

TARGET_DIR = Path("/home/z2578wan/projects/def-penghu-ab/z2578wan/activefire/dataset/scene_patches/LC08_L1TP_046031_20200908_20200908_01_RT_patches")
EXPECTED_SIZE = (256, 256)

checked = 0
removed = 0
skipped = 0

for tif_path in TARGET_DIR.iterdir():
    if tif_path.suffix.lower() not in {".tif", ".tiff"}:
        continue
    try:
        with rasterio.open(tif_path) as ds:
            width, height = ds.width, ds.height
            checked += 1
            if (width, height) != EXPECTED_SIZE:
                print(f"Removing {tif_path} (size {(width, height)})")
                tif_path.unlink()
                removed += 1
    except Exception as e:
        print(f"Skipping {tif_path}: {e}")
        skipped += 1

print(f"Checked: {checked}, removed: {removed}, kept: {checked - removed}, skipped: {skipped}")