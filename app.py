import torch
import pickle
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download

# -------------------------------
# LOAD MODEL
# -------------------------------
MODEL_REPO = "Ishitaagrawal03/medical"  # 🔥 CHANGE THIS

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Load label encoder
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# -------------------------------
# MAIN FUNCTION
# -------------------------------
def process_audio(audio):
    if audio is None:
        return "No audio provided", "", ""

    # Transcription
    result = whisper_model.transcribe(audio)
    text = result["text"]

    # Prediction
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    pred_id = torch.argmax(logits, dim=1).item()

    probs = torch.softmax(logits, dim=1)
    confidence = probs[0][pred_id].item()

    prediction = label_encoder.inverse_transform([pred_id])[0]

    return text, prediction, f"{round(confidence*100,1)}%"

# -------------------------------
# UI
# -------------------------------
demo = gr.Interface(
    fn=process_audio,
    inputs=gr.Audio(type="filepath", label="Upload Audio (wav/mp3)"),
    outputs=[
        gr.Text(label="Transcription"),
        gr.Text(label="Predicted Condition"),
        gr.Text(label="Confidence")
    ],
    title="🩺 Medical AI Assistant",
    description="Upload audio → get transcription + diagnosis"
)

# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    demo.launch()