# Image Inpainting with LaMa

This project uses the LaMa model to perform image inpainting. The user can select regions of interest (ROIs) in an image, and the script will use the Laa model to fill in those regions.

## Execution Flow

1.  **Load Image:** The script loads an image from the path provided as a command-line argument. It supports HEIC and other common image formats.

2.  **Select ROIs:** The user is prompted to select one or more rectangular regions of interest (ROIs) on the image.

3.  **Create Mask:** A mask is created based on the selected ROIs.

4.  **Save Temporary Files:** The original image and the mask are saved to the `temp_in` directory.

5.  **Run LaMa Prediction:** The LaMa prediction script is executed to inpaint the masked regions of the image. The output is saved in the `temp_out` directory.

6.  **Display Results:** The original image, the mask, and the inpainted image are displayed to the user.

7.  **Save Result:** The final inpainted image is saved to disk.

## Usage

```bash
python main.py <path_to_image> [output_path]
```
