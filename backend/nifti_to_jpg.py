import nibabel as nib
import numpy as np
from PIL import Image
import os

def nifti_to_jpg(nifti_path):
    """Convert a NIfTI file to JPEG in the same location."""
    # Load NIfTI
    voxel_data = nib.load(nifti_path).get_fdata()
    voxel_data = voxel_data.astype(np.float32)
    
    # Extract middle slice
    mid_slice = voxel_data[:, :, voxel_data.shape[2]//2]
    
    # Normalize to 0-255
    mid_slice = (mid_slice - mid_slice.min()) / (mid_slice.max() - mid_slice.min())
    mid_slice = (mid_slice * 255).astype(np.uint8)
    
    # Convert to RGB image
    image = Image.fromarray(mid_slice)
    image = image.convert("RGB")
    
    # Save as JPEG (same folder, different extension)
    jpg_path = nifti_path.replace(".nii", ".jpg")
    image.save(jpg_path)
    
    print(f"Converted: {nifti_path} → {jpg_path}")
    return jpg_path

# Convert all NIfTI files in the folder
covid_folder = "app/datasets/region/abdomen/covid/"  # Your folder path

# Check if folder exists
if not os.path.exists(covid_folder):
    print(f"Folder not found: {covid_folder}")
    print("Please update the path in the script.")
    exit()

converted_count = 0
for filename in os.listdir(covid_folder):
    if filename.endswith(".nii"):
        nifti_path = os.path.join(covid_folder, filename)
        nifti_to_jpg(nifti_path)
        converted_count += 1

print(f"\nConversion complete! {converted_count} files converted.")
print(f"JPEG files are in: {covid_folder}")