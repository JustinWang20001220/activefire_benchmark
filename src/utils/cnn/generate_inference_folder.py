import os
import sys
from models import *
from generator import *
import cv2
import argparse
import time
import json

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Generate fire detection inference on images')
parser.add_argument('-i', '--input', required=True, help='Input directory containing images')
parser.add_argument('-o', '--output', required=True, help='Output directory for predictions')
parser.add_argument('--metrics-output', default=None, help='Output JSON file for metrics (optional)')

args = parser.parse_args()

IMAGE_PATH = args.input
OUTPUT_PATH = args.output
METRICS_OUTPUT = args.metrics_output

# Use the MIG device from the environment, or default to GPU 0
CUDA_DEVICE = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
N_CHANNELS = 10
N_FILTERS = 64

MASK_ALGORITHM = 'Kumar-Roy'
MODEL_NAME = 'unet'
IMAGE_SIZE = (256, 256)
TH_FIRE = 0.25

MODEL_FOLDER_NAME = 'kumar-roy' if MASK_ALGORITHM == 'Kumar-Roy' else MASK_ALGORITHM
ARCHITECTURE = '{}_{}f_2conv_{}'.format(MODEL_NAME, N_FILTERS, '10c' if N_CHANNELS == 10 else '762')

WEIGHTS_FILE = '../../train/{}/{}/train_output/model_{}_{}_final_weights.h5'.format(MODEL_FOLDER_NAME, ARCHITECTURE, MODEL_NAME, MASK_ALGORITHM)

print(ARCHITECTURE)
print(WEIGHTS_FILE)

if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)

os.environ["CUDA_VISIBLE_DEVICES"] = str(CUDA_DEVICE)

# Time model creation
model_start = time.time()
model = get_model(MODEL_NAME, input_height=IMAGE_SIZE[0], input_width=IMAGE_SIZE[1], n_filters=N_FILTERS, n_channels=N_CHANNELS)
model.summary()

print('Loading weights...')
model.load_weights(WEIGHTS_FILE)
print('Weights Loaded')

model_end = time.time()
model_time = model_end - model_start

# Collect all candidate images
valid_exts = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}
image_files = sorted(
    f for f in os.listdir(IMAGE_PATH)
    if os.path.splitext(f)[1].lower() in valid_exts
)

if not image_files:
    raise FileNotFoundError(f'No images with extensions {valid_exts} found in {IMAGE_PATH}')

# Time inference
inference_start = time.time()

for fname in image_files:
    img_path = os.path.join(IMAGE_PATH, fname)
    print(f'IMAGE: {img_path}')

    img = get_img_arr(img_path)
    y_pred = model.predict(np.array([img]), batch_size=1)
    y_pred = y_pred[0, :, :, 0] > TH_FIRE
    y_pred = np.array(y_pred * 255, dtype=np.uint8)

    output_image = os.path.join(OUTPUT_PATH, fname)
    cv2.imwrite(output_image, cv2.cvtColor(y_pred, cv2.COLOR_RGB2BGR))

# BATCH_SIZE = 64

# batch_imgs = []
# batch_names = []

# for fname in image_files:
#     img = get_img_arr(os.path.join(IMAGE_PATH, fname))
#     batch_imgs.append(img)
#     batch_names.append(fname)

#     if len(batch_imgs) == BATCH_SIZE:
#         preds = model.predict(
#             np.array(batch_imgs),
#             batch_size=BATCH_SIZE,
#             verbose=0
#         )

#         for p, name in zip(preds, batch_names):
#             mask = (p[:, :, 0] > TH_FIRE).astype(np.uint8) * 255
#             cv2.imwrite(os.path.join(OUTPUT_PATH, name), mask)

#         batch_imgs.clear()
#         batch_names.clear()

# # leftovers
# if batch_imgs:
#     preds = model.predict(np.array(batch_imgs), batch_size=len(batch_imgs), verbose=0)

inference_end = time.time()
total_inference_time = inference_end - inference_start

# Count output files and calculate size
output_files = [f for f in os.listdir(OUTPUT_PATH) if os.path.isfile(os.path.join(OUTPUT_PATH, f))]
infer_output_count = len(output_files)
infer_output_size_mb = sum(
    os.path.getsize(os.path.join(OUTPUT_PATH, f)) / (1024**2)
    for f in output_files
)
weights_size_mb = os.path.getsize(WEIGHTS_FILE) / (1024**2) if os.path.exists(WEIGHTS_FILE) else 0.0
per_patch_infer = total_inference_time / len(image_files) if image_files else 0.0

print(f'\n========== Overall Summary ==========')
print(f'Model loading time: {model_time:.2f} seconds')
print(f'Total inference time: {total_inference_time:.2f} seconds')
print(f'Per-patch inference time: {per_patch_infer:.4f} seconds')
print(f'Grand total: {model_time + total_inference_time:.2f} seconds')

# Write metrics to JSON if requested
if METRICS_OUTPUT:
    metrics = {
        "model_weight_load_time_sec": model_time,
        "model_weight_size_mb": weights_size_mb,
        "inferencing_time_sec": total_inference_time,
        "inferencing_time_per_patch_sec": per_patch_infer,
        "infer_output_count": infer_output_count,
        "infer_output_size_mb": infer_output_size_mb,
    }
    with open(METRICS_OUTPUT, 'w') as f:
        json.dump(metrics, f)
    print(f'Metrics written to: {METRICS_OUTPUT}')