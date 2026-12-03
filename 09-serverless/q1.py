
import onnxruntime as ort

session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"]
)

print("Model Inputs:")
for item in session.get_inputs():
    print(f"Name: {item.name}")
    print(f"Shape: {item.shape}")
    print(f"Type: {item.type}")

print("\nModel Outputs:")
for item in session.get_outputs():
    print(f"Name: {item.name}")
    print(f"Shape: {item.shape}")
    print(f"Type: {item.type}")
