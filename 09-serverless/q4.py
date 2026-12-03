
import numpy as np
import onnxruntime as ort
from PIL import Image

# Load and preprocess image
img = Image.open("sample.jpeg").convert("RGB")
img = img.resize((200, 200), Image.Resampling.BILINEAR)

img_array = np.array(img).astype(np.float32) / 255.0

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

img_array = (img_array - mean) / std

# Convert HWC to CHW and add batch dimension
input_data = np.transpose(img_array, (2, 0, 1))
input_data = np.expand_dims(input_data, axis=0).astype(np.float32)

# Load ONNX model
session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"]
)

# Run inference
result = session.run(
    ["output"],
    {"input": input_data}
)

straight_probability = float(result[0][0][0])

print(f"Straight Probability: {straight_probability:.3f}")
