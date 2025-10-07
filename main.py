import cv2
import numpy as np
from PIL import Image
import pillow_heif
import os
import subprocess
import sys

# Check if an image path is provided as a command-line argument
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    print("Usage: python main.py <path_to_image> [output_path]")
    sys.exit(1)

# 讀取圖片

try:
    if image_path.lower().endswith(".heic"):
        # Read the HEIC file and convert it to an OpenCV format
        heif_file = pillow_heif.read_heif(image_path)
        image = Image.frombytes(
            heif_file.mode,
            heif_file.size,
            heif_file.data,
            "raw",
        )
        rgb_img = np.array(image)
        img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read image file at {image_path}")
            sys.exit(1)
except Exception as e:
    print(f"Error reading image file: {e}")
    sys.exit(1)

# Let the user select multiple regions of interest (ROIs)
rois = cv2.selectROIs("Select ROIs", img, fromCenter=False, showCrosshair=True)
cv2.destroyWindow("Select ROIs")

# 建立一個與原圖大小相同的空白遮罩
mask = np.zeros(img.shape[:2], dtype="uint8")

# Create a rectangular mask from the selected ROIs
for roi in rois:
    (x, y, w, h) = roi
    cv2.rectangle(mask, (x, y), (x + w, y + h), (255, 255, 255), -1)

# Save the original image and the mask to the temp_in directory
temp_in_dir = '/Users/xiaomi/workspace/opencv_test/temp_in'
temp_out_dir = '/Users/xiaomi/workspace/opencv_test/temp_out'
os.makedirs(temp_in_dir, exist_ok=True)
os.makedirs(temp_out_dir, exist_ok=True)
image_name = "image.png"
mask_name = "image_mask001.png"
cv2.imwrite(os.path.join(temp_in_dir, image_name), img)
cv2.imwrite(os.path.join(temp_in_dir, mask_name), mask)

# Run the LaMa prediction script
lama_dir = '/Users/xiaomi/workspace/opencv_test/lama'
predict_script = os.path.join(lama_dir, 'bin', 'predict.py')
model_path = lama_dir
python_executable = "/Users/xiaomi/workspace/opencv_test/.venv/bin/python"

cmd = [
    python_executable,
    predict_script,
    f'model.path={model_path}',
    f'indir={temp_in_dir}',
    f'outdir={temp_out_dir}'
]

my_env = os.environ.copy()
my_env["PYTHONPATH"] = lama_dir

subprocess.run(cmd, cwd=lama_dir, env=my_env)

# Read the inpainted image
inpainted_image_name = "image_mask001.png"
inpainted_image_path = os.path.join(temp_out_dir, inpainted_image_name)
inpainted_img = cv2.imread(inpainted_image_path)

# 顯示與儲存結果
cv2.imshow('Original Image', img)
cv2.imshow('Mask', mask)
cv2.imshow('Inpainted Image', inpainted_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
if len(sys.argv) > 2:
    output_path = sys.argv[2]
else:
    output_path = 'text_removed_image.png'
cv2.imwrite(output_path, inpainted_img)