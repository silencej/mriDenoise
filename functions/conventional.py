import numpy as np
# import cv2
from skimage.restoration import denoise_nl_means, estimate_sigma
import bm3d  # Install: pip install bm3d
import sys

import os

import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import UID

def create_output_file_path(input_file_path, out_dir, postfix=""):
  """
  Creates an output file path using the input filename and an output directory.

  Args:
    input_file_path: The path to the input file.
    out_dir: The directory where the output file will be saved.

  Returns:
    The full path to the output file.
  """
  # Create the output directory if it doesn't exist
  os.makedirs(out_dir, exist_ok=True)
  
  # Get the base name of the input file (e.g., 'my_file.txt' from '/path/to/my_file.txt')
  file_name = os.path.basename(input_file_path) + postfix

  # Join the output directory with the file name to create the full output path
  output_file_path = os.path.join(out_dir, file_name)

  return output_file_path

def denoise_image_file(input_path, out_dir, method="NL_MEANS", sigma=None):
    output_path = create_output_file_path(input_path, out_dir, "_"+method)
    
    try:
        # Read the DICOM file
        ds = pydicom.dcmread(input_path)
        print(f"Reading DICOM file from: {input_path}")

        # Check if the DICOM file contains pixel data
        if 'PixelData' in ds:
            # Get the pixel data as a NumPy array
            pixel_array = ds.pixel_array

            # --- Image Filtering ---
            # Apply a Gaussian filter to the image data
            # The sigma parameter controls the standard deviation of the Gaussian kernel
            # This helps to blur the image and reduce noise
            filtered_image = denoise_image(pixel_array, method, sigma)

            # Convert the filtered image back to the original data type
            filtered_image_uint16 = filtered_image.astype(ds.pixel_array.dtype)

            # Update the pixel data in the DICOM dataset
            ds.PixelData = filtered_image_uint16.tobytes()

            # --- Saving the new DICOM file ---
            # Update the SOPInstanceUID to ensure the new file is unique
            ds.SOPInstanceUID = pydicom.uid.generate_uid()

            # Save the modified dataset to a new DICOM file
            ds.save_as(output_path)
            print(f"Successfully filtered and saved DICOM file to: {output_path}")

        else:
            print("Error: The DICOM file does not contain pixel data.")

    except Exception as e:
        print(f"An error occurred: {e}")

def denoise_image(image, method="NL_MEANS", sigma=None):
    """
    Denoises a medical image using specified method.

    Args:
        image (numpy.ndarray): The input image (grayscale or color).
        method (str): The denoising method to use. Options: "NL_MEANS", "BM3D", "WIENER".
        sigma (float, optional): The noise standard deviation. If None, it will be estimated.

    Returns:
        numpy.ndarray: The denoised image.
        
    Raises:
        ValueError: If an invalid method is specified.
    """

    if image.ndim == 3:  # Color image
        denoised_image = np.zeros_like(image, dtype=np.float64)  # Initialize with correct type
        for c in range(3):  # Denoise each channel independently
          denoised_image[:, :, c] = denoise_image(image[:, :, c], out_dir, method, sigma)  # Recursive call for each channel
        return denoised_image.astype(np.uint8) # Convert back to uint8 for image display

    if sigma is None:
        sigma = np.mean(estimate_sigma(image))  # Robust sigma estimation

    if method == "NL_MEANS":
        patch_size = 5  # Adjust as needed
        patch_distance = 7  # Adjust as needed

        denoised = denoise_nl_means(image, patch_size=patch_size, patch_distance=patch_distance, fast_mode=False, sigma=sigma)  # fast_mode can be faster but less accurate
        return (denoised * 255).astype(np.uint8) # NL means returns float between 0 and 1, so convert it back

    elif method == "BM3D":
        sigma_est = np.mean(estimate_sigma(image))
        denoised = bm3d.bm3d(image, sigma_psd=sigma_est)
        return denoised.astype(np.uint8)

    elif method == "WIENER": # Example Wiener Filter (simple, not state-of-the-art for medical)
        # Convert image to float for calculations
        img_float = image.astype(np.float64)

        # Estimate the power spectrum of the noise (simplified here)
        f = np.fft.fft2(img_float)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20*np.log(np.abs(fshift))
        noise_power = np.var(magnitude_spectrum) # A very rough estimate

        # Wiener filter
        k = 0.1 # Adjust this parameter
        wiener_filter = np.conj(fshift) / (np.abs(fshift)**2 + k * noise_power)
        filtered_fshift = fshift * wiener_filter
        filtered_f = np.fft.ifftshift(filtered_fshift)
        img_filtered = np.fft.ifft2(filtered_f)

        return np.abs(img_filtered).astype(np.uint8)  # Convert back to uint8

    else:
        raise ValueError("Invalid denoising method specified.")



# Example Usage:
if __name__ == "__main__":

    if len(sys.argv) < 2:
        raise f"{sys.argv[0]} input_img"

    noisy_image = sys.argv[1]
    # image_path = sys.argv[1]
    # noisy_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load as grayscale. Use cv2.IMREAD_COLOR for color.

    out_dir = "output"

    if noisy_image is None:
        print(f"Error: Could not load image at {image_path}")
        exit()

    denoised_nl = denoise_image_file(noisy_image, out_dir, method="NL_MEANS")
    denoised_bm3d = denoise_image_file(noisy_image, out_dir, method="BM3D")
    denoised_wiener = denoise_image_file(noisy_image, out_dir, method="WIENER")

    # cv2.imshow("Noisy Image", noisy_image)
    # cv2.imshow("Denoised (NL_MEANS)", denoised_nl)
    # cv2.imshow("Denoised (BM3D)", denoised_bm3d)
    # cv2.imshow("Denoised (Wiener)", denoised_wiener)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    # # Save the denoised images (optional)
    # cv2.imwrite("denoised_nl.png", denoised_nl)
    # cv2.imwrite("denoised_bm3d.png", denoised_bm3d)
    # cv2.imwrite("denoised_wiener.png", denoised_wiener)
