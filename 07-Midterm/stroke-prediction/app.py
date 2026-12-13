"""
Stroke Prediction — Gradio application for Hugging Face Spaces.
Educational demonstration only; not for medical diagnosis.
"""
import math
import pickle
import re
from pathlib import Path

import gradio as gr

MODEL_PATH = Path(__file__).resolve().parent / "stroke_prediction_model.bin"

with MODEL_PATH.open("rb") as f:
    package = pickle.load(f)

model = package["model"]
dv = package["dv"]
threshold = float(package["threshold"])
numerical_medians = package["numerical_medians"]
categorical_modes = package["categorical_modes"]
numerical_features = package["numerical_features"]
categorical_features = package["categorical_features"]
feature_columns = package["feature_columns"]
bmi_upper_cap = float(package["bmi_upper_cap"])
model_name = package.get("model_name", "XGBoost")


def predict_stroke(gender, age, hypertension, heart_disease, ever_married,
                   work_type, residence_type, avg_glucose_level, bmi,
                   smoking_status):
    patient = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status,
    }

    processed = {}
    for column in numerical_features:
        value = patient.get(column)
        if value is None or value == "":
            value = numerical_medians[column]
        else:
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise gr.Error(f"Invalid numerical value for '{column}'.")
            if not math.isfinite(value):
                raise gr.Error(f"'{column}' must be a finite number.")
        processed[column] = value

    if "bmi" in processed:
        processed["bmi"] = min(processed["bmi"], bmi_upper_cap)

    for column in categorical_features:
        value = patient.get(column)
        if value is None or value == "":
            value = categorical_modes[column]
        else:
            value = str(value).strip().lower()
            value = re.sub(r"\\s+", "_", value)
        processed[column] = value

    unknown_fields = set(processed) - set(feature_columns)
    if unknown_fields:
        raise gr.Error(f"Unexpected feature fields: {sorted(unknown_fields)}")

    X = dv.transform([processed])
    probability = float(model.predict_proba(X)[0, 1])
    prediction = int(probability >= threshold)

    result = "Higher predicted risk in this model" if prediction else "Lower predicted risk in this model"
    details = f"Class: {prediction} | Threshold: {threshold:.2f} | Model: {model_name}"
    return result, f"{probability:.2%}", details


with gr.Blocks(title="Stroke Prediction") as demo:
    gr.Markdown(
        "# Stroke Prediction\n"
        "Estimate the model's predicted stroke probability from demographic "
        "and health indicators.\n\n"
        "**Educational demonstration only — not a medical diagnosis.**"
    )

    with gr.Row():
        with gr.Column():
            gender = gr.Dropdown(["female", "male", "other"], value="female", label="Gender")
            age = gr.Number(value=50, label="Age", precision=1)
            hypertension = gr.Dropdown([0, 1], value=0, label="Hypertension (0 = No, 1 = Yes)")
            heart_disease = gr.Dropdown([0, 1], value=0, label="Heart disease (0 = No, 1 = Yes)")
            ever_married = gr.Dropdown(["no", "yes"], value="yes", label="Ever married")
        with gr.Column():
            work_type = gr.Dropdown(
                ["private", "self-employed", "govt_job", "children", "never_worked"],
                value="private", label="Work type"
            )
            residence_type = gr.Dropdown(["urban", "rural"], value="urban", label="Residence type")
            avg_glucose_level = gr.Number(value=100.0, label="Average glucose level")
            bmi = gr.Number(value=28.0, label="BMI")
            smoking_status = gr.Dropdown(
                ["never smoked", "formerly smoked", "smokes", "unknown"],
                value="never smoked", label="Smoking status"
            )

    predict_button = gr.Button("Predict stroke probability", variant="primary")
    prediction_output = gr.Textbox(label="Model result", interactive=False)
    probability_output = gr.Textbox(label="Estimated probability", interactive=False)
    details_output = gr.Textbox(label="Prediction details", interactive=False)

    predict_button.click(
        predict_stroke,
        inputs=[
            gender, age, hypertension, heart_disease, ever_married,
            work_type, residence_type, avg_glucose_level, bmi, smoking_status
        ],
        outputs=[prediction_output, probability_output, details_output],
    )

    gr.Markdown(
        "---\n**Disclaimer:** This application is for educational purposes only. "
        "Its estimates are not medical advice and must not be used for diagnosis, "
        "screening, treatment, or emergency decisions."
    )

if __name__ == "__main__":
    demo.launch()
