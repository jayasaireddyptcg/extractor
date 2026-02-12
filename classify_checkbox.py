import numpy as np

def is_checked(binary_image, bbox):
    x, y, w, h = bbox

    # Remove border region
    padding = 4
    roi = binary_image[y+padding:y+h-padding, x+padding:x+w-padding]

    if roi.size == 0:
        return False

    total_pixels = roi.size
    white_pixels = np.sum(roi == 255)

    ratio = white_pixels / total_pixels

    # Threshold (tune between 0.08–0.18 if needed)
    return ratio > 0.12
