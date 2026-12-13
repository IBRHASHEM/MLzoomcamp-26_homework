
import numpy as np
from PIL import Image

# Load image and convert to RGB
img = Image.open("sample.jpeg").convert("RGB")

# Resize image
img = img.resize((200, 200), Image.Resampling.BILINEAR)

# Convert to float32 and scale to [0, 1]
img_array = np.array(img).astype(np.float32) / 255.0

# Normalize using ImageNet mean and std
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

img_array = (img_array - mean) / std

# Convert HWC to CHW
img_array = np.transpose(img_array, (2, 0, 1))

# First value of the Red channel
first_red_value = img_array[0, 0, 0]

print(f"Q3 Answer: {first_red_value:.3f}")
