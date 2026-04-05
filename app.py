import torch
import pickle
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download

# -------------------------------
# LOAD MODEL
# -------------------------------
MODEL_REPO = "Ishitaagrawal03/Audio-Medical"  # 🔥 CHANGE THIS

tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
model.eval()

# Load label encoder
label_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="label_encoder.pkl"
)

with open(label_path, "rb") as f:
    label_encoder = pickle.load(f)

# -------------------------------
# PREDICTION FUNCTION
# -------------------------------
def predict(text):
    if not text.strip():
        return "Please enter symptoms", ""

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    predicted_class_id = torch.argmax(logits, dim=1).item()

    probs = torch.softmax(logits, dim=1)
    confidence = probs[0][predicted_class_id].item()

    prediction = label_encoder.inverse_transform([predicted_class_id])[0]

    return prediction, f"{round(confidence * 100, 1)}%"

# -------------------------------
# UI
# -------------------------------
demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Enter symptoms (e.g. fever, cough, headache)"
    ),
    outputs=[
        gr.Text(label="Predicted Condition"),
        gr.Text(label="Confidence")
    ],
    title="🩺 Medical AI Assistant",
    description="Analyze symptoms using AI",
    allow_flagging="never"
)

# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    demo.launch()