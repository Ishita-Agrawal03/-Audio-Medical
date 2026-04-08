import torch
import pickle
import gradio as gr
import whisper
from transformers import AutoTokenizer, DistilBertForSequenceClassification
from huggingface_hub import hf_hub_download

# ─────────────────────────────────────────
# MEDICAL KNOWLEDGE BASE
# ─────────────────────────────────────────
medical_knowledge = {
    "Acne": {
        "causes": ["Hormonal changes", "Oily skin", "Bacterial infection"],
        "advice": ["Keep skin clean", "Avoid oily products", "Do not squeeze pimples"],
        "warning": "Consult a doctor if severe or persistent"
    },
    "Back pain": {
        "causes": ["Muscle strain", "Poor posture", "Injury"],
        "advice": ["Maintain proper posture", "Apply heat or cold packs", "Do light stretching"],
        "warning": "Consult a doctor if pain persists or worsens"
    },
    "Blurry vision": {
        "causes": ["Eye strain", "Vision problems", "Fatigue"],
        "advice": ["Rest your eyes", "Reduce screen time", "Ensure proper lighting"],
        "warning": "Consult a doctor if sudden or severe"
    },
    "Body feels weak": {
        "causes": ["Fatigue", "Dehydration", "Nutritional deficiency"],
        "advice": ["Get adequate rest", "Stay hydrated", "Eat balanced meals"],
        "warning": "Consult a doctor if weakness continues"
    },
    "Cough": {
        "causes": ["Cold", "Infection", "Allergy"],
        "advice": ["Drink warm fluids", "Avoid cold drinks", "Use steam inhalation"],
        "warning": "Consult a doctor if cough lasts more than a few days"
    },
    "Ear ache": {
        "causes": ["Infection", "Wax buildup", "Pressure changes"],
        "advice": ["Avoid inserting objects", "Apply warm compress", "Keep ears dry"],
        "warning": "Consult a doctor if pain is severe"
    },
    "Emotional pain": {
        "causes": ["Stress", "Anxiety", "Personal issues"],
        "advice": ["Talk to someone you trust", "Practice relaxation", "Take breaks"],
        "warning": "Consult a professional if it affects daily life"
    },
    "Feeling cold": {
        "causes": ["Weather", "Low immunity", "Infection"],
        "advice": ["Wear warm clothes", "Drink warm fluids", "Rest well"],
        "warning": "Consult a doctor if accompanied by fever"
    },
    "Feeling dizzy": {
        "causes": ["Low blood pressure", "Dehydration", "Fatigue"],
        "advice": ["Sit or lie down", "Stay hydrated", "Avoid sudden movements"],
        "warning": "Consult a doctor if frequent"
    },
    "Foot ache": {
        "causes": ["Overuse", "Injury", "Improper footwear"],
        "advice": ["Rest your foot", "Wear comfortable shoes", "Apply ice"],
        "warning": "Consult a doctor if swelling or severe pain"
    },
    "Hair falling out": {
        "causes": ["Stress", "Hormonal imbalance", "Nutritional deficiency"],
        "advice": ["Maintain healthy diet", "Avoid harsh chemicals", "Reduce stress"],
        "warning": "Consult a doctor if excessive hair loss"
    },
    "Hard to breath": {
        "causes": ["Asthma", "Allergy", "Respiratory issue"],
        "advice": ["Sit upright", "Avoid allergens", "Stay calm"],
        "warning": "⚠️ Seek immediate medical attention"
    },
    "Head ache": {
        "causes": ["Stress", "Dehydration", "Eye strain"],
        "advice": ["Rest in a quiet place", "Stay hydrated", "Avoid screens"],
        "warning": "Consult a doctor if severe or frequent"
    },
    "Heart hurts": {
        "causes": ["Stress", "Heart-related issue", "Muscle strain"],
        "advice": ["Rest immediately", "Avoid exertion", "Stay calm"],
        "warning": "⚠️ Seek immediate medical attention"
    },
    "Infected wound": {
        "causes": ["Bacterial infection", "Poor hygiene"],
        "advice": ["Clean the wound", "Keep it covered", "Avoid touching"],
        "warning": "Consult a doctor if swelling or pus"
    },
    "Injury from sports": {
        "causes": ["Physical impact", "Overuse"],
        "advice": ["Rest the injured area", "Apply ice", "Avoid strain"],
        "warning": "Consult a doctor if severe pain"
    },
    "Internal pain": {
        "causes": ["Organ-related issue", "Infection"],
        "advice": ["Rest", "Avoid heavy activity"],
        "warning": "Consult a doctor immediately"
    },
    "Joint pain": {
        "causes": ["Arthritis", "Injury", "Overuse"],
        "advice": ["Do light exercise", "Apply warm compress", "Rest joints"],
        "warning": "Consult a doctor if persistent"
    },
    "Knee pain": {
        "causes": ["Injury", "Overuse", "Arthritis"],
        "advice": ["Rest knee", "Apply ice", "Avoid strain"],
        "warning": "Consult a doctor if swelling"
    },
    "Muscle pain": {
        "causes": ["Overuse", "Strain", "Exercise"],
        "advice": ["Rest muscles", "Apply heat", "Stay hydrated"],
        "warning": "Consult a doctor if severe"
    },
    "Neck pain": {
        "causes": ["Poor posture", "Strain", "Sleeping position"],
        "advice": ["Maintain posture", "Do gentle stretches", "Apply heat"],
        "warning": "Consult a doctor if persistent"
    },
    "Open wound": {
        "causes": ["Injury", "Accident"],
        "advice": ["Clean wound", "Apply bandage", "Keep area sterile"],
        "warning": "Consult a doctor if deep wound"
    },
    "Shoulder pain": {
        "causes": ["Strain", "Injury", "Overuse"],
        "advice": ["Rest shoulder", "Apply ice", "Avoid lifting heavy"],
        "warning": "Consult a doctor if severe"
    },
    "Skin issue": {
        "causes": ["Allergy", "Infection", "Dry skin"],
        "advice": ["Keep skin clean", "Use moisturizer", "Avoid irritants"],
        "warning": "Consult a doctor if condition worsens"
    },
    "Stomach ache": {
        "causes": ["Indigestion", "Gas", "Infection"],
        "advice": ["Eat light food", "Stay hydrated", "Avoid spicy food"],
        "warning": "Consult a doctor if severe pain"
    }
}


def get_medical_response(label):
    return medical_knowledge.get(label, {
        "causes": ["Unknown"],
        "advice": ["Please monitor your symptoms and take rest"],
        "warning": "Consult a doctor for proper diagnosis"
    })


# ─────────────────────────────────────────
# HTML BUILDER — Confidence bar + suggestions
# (merged from the HTML frontend file)
# ─────────────────────────────────────────
def build_results_html(condition, confidence_pct_str, data):
    """
    Renders the confidence bar AND the clinical recommendation cards
    in one HTML block — replicating the full HTML frontend output.
    """
    is_urgent = "⚠️" in data["warning"]
    conf_val = float(confidence_pct_str.replace("%", ""))

    # Confidence bar colour: green > 85, amber 65-85, red < 65
    if conf_val >= 85:
        bar_color = "linear-gradient(90deg, #1a6fa8, #27ae60)"
    elif conf_val >= 65:
        bar_color = "linear-gradient(90deg, #1a6fa8, #e67e22)"
    else:
        bar_color = "linear-gradient(90deg, #c0392b, #e74c3c)"

    causes_html = "".join(f'<li class="sug-item">{c}</li>' for c in data["causes"])
    advice_html = "".join(f'<li class="sug-item advice-item">{a}</li>' for a in data["advice"])

    warning_style = (
        "background:rgba(231,76,60,0.10);border:1px solid rgba(231,76,60,0.38);color:#e87676;"
        if is_urgent else
        "background:rgba(230,126,34,0.08);border:1px solid rgba(230,126,34,0.25);color:#d4955a;"
    )
    warning_icon = "🚨" if is_urgent else "⚕️"

    return f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&display=swap');
      .mv-wrap {{ font-family:'DM Sans',sans-serif; margin-top:6px; }}

      /* ── Confidence bar ── */
      .conf-section {{ margin-bottom: 20px; }}
      .conf-label {{
        font-size:10px; letter-spacing:1.3px; text-transform:uppercase;
        color:#3d6080; font-weight:500; margin-bottom:6px;
      }}
      .conf-row {{
        display:flex; align-items:center; gap:12px;
      }}
      .conf-track {{
        flex:1; height:6px; background:rgba(52,152,219,0.10);
        border-radius:3px; overflow:hidden;
      }}
      .conf-fill {{
        height:100%; border-radius:3px;
        background:{bar_color};
        width:{conf_val}%;
        transition: width 1s ease;
      }}
      .conf-value {{
        font-size:15px; font-weight:600; color:#c5d8eb;
        min-width:46px; text-align:right;
      }}

      /* ── Suggestion cards ── */
      .sug-header {{
        display:flex; align-items:center; gap:10px; margin-bottom:14px;
      }}
      .sug-title {{
        font-size:12px; letter-spacing:1px; text-transform:uppercase;
        color:#52c07e; font-weight:500;
      }}
      .badge {{
        background:rgba(39,174,96,0.12); border:1px solid rgba(39,174,96,0.25);
        color:#52c07e; padding:2px 10px; border-radius:20px; font-size:12px;
      }}
      .sug-grid {{
        display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px;
      }}
      @media(max-width:600px){{ .sug-grid {{ grid-template-columns:1fr; }} }}
      .sug-card {{
        background:#0f1e37; border:1px solid rgba(52,152,219,0.15);
        border-radius:10px; padding:14px;
      }}
      .card-title {{
        font-size:11px; letter-spacing:0.8px; text-transform:uppercase;
        font-weight:500; margin-bottom:10px;
      }}
      .causes-title  {{ color:#5b8db8; }}
      .advice-title  {{ color:#52c07e; }}
      .warn-title    {{ color:#e67e22; }}
      .sug-list {{
        list-style:none; padding:0; margin:0;
        display:flex; flex-direction:column; gap:7px;
      }}
      .sug-item {{
        font-size:13px; color:#8db8d4;
        display:flex; align-items:flex-start; gap:7px; line-height:1.4;
      }}
      .sug-item::before {{
        content:''; width:5px; height:5px; border-radius:50%;
        background:#3d6080; margin-top:5px; flex-shrink:0;
      }}
      .advice-item::before {{ background:#27ae60; }}
      .warn-box {{
        border-radius:8px; padding:12px; font-size:13px;
        display:flex; align-items:flex-start; gap:9px; line-height:1.4;
        {warning_style}
      }}

      /* ── Disclaimer ── */
      .mv-disclaimer {{
        margin-top:16px; text-align:center;
        font-size:11px; color:#3d6080; line-height:1.6;
        border-top:1px solid rgba(52,152,219,0.10); padding-top:12px;
      }}
    </style>

    <div class="mv-wrap">

      <!-- Confidence Bar -->
      <div class="conf-section">
        <div class="conf-label">Confidence Score</div>
        <div class="conf-row">
          <div class="conf-track">
            <div class="conf-fill"></div>
          </div>
          <div class="conf-value">{confidence_pct_str}</div>
        </div>
      </div>

      <!-- Clinical Recommendations -->
      <div class="sug-header">
        <span style="font-size:18px;">💊</span>
        <span class="sug-title">Clinical Recommendations</span>
        <span class="badge">{condition}</span>
      </div>

      <div class="sug-grid">
        <div class="sug-card">
          <div class="card-title causes-title">🔬 Possible Causes</div>
          <ul class="sug-list">{causes_html}</ul>
        </div>
        <div class="sug-card">
          <div class="card-title advice-title">💡 Recommended Steps</div>
          <ul class="sug-list">{advice_html}</ul>
        </div>
        <div class="sug-card">
          <div class="card-title warn-title">⚠ Clinical Notice</div>
          <div class="warn-box">{warning_icon} {data["warning"]}</div>
        </div>
      </div>

      <div class="mv-disclaimer">
        ⚕️ MediVoice AI is an assistive tool only. It does not replace professional medical diagnosis.<br>
        Always consult a qualified healthcare provider for medical decisions.
      </div>

    </div>
    """


# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
MODEL_PATH = "Ishitaagrawal03/medical"

print("Loading Whisper model...")
whisper_model = whisper.load_model("base")

print("Loading DistilBERT tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
bert_model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
bert_model.eval()

print("Loading label encoder...")
label_path = hf_hub_download(repo_id=MODEL_PATH, filename="label_encoder.pkl")
with open(label_path, "rb") as f:
    label_encoder = pickle.load(f)

print("All models loaded successfully.")


# ─────────────────────────────────────────
# MAIN INFERENCE FUNCTION
# ─────────────────────────────────────────
def process_audio(audio):
    if audio is None:
        return "No audio provided.", "", ""

    # Step 1 – Transcribe with Whisper
    result = whisper_model.transcribe(audio)
    text = result["text"].strip()

    # Step 2 – Classify with DistilBERT
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = bert_model(**inputs)

    logits = outputs.logits
    pred_id = torch.argmax(logits, dim=1).item()
    probs = torch.softmax(logits, dim=1)
    confidence = probs[0][pred_id].item()

    prediction = label_encoder.inverse_transform([pred_id])[0]
    confidence_str = f"{round(confidence * 100, 1)}%"

    # Step 3 – Build rich HTML output (confidence bar + suggestion cards)
    medical_data = get_medical_response(prediction)
    results_html = build_results_html(prediction, confidence_str, medical_data)

    return text, prediction, results_html


# ─────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Playfair+Display:wght@500;600&display=swap');

body, .gradio-container {
    background: linear-gradient(135deg, #0a1628 0%, #0d2040 50%, #0a1628 100%) !important;
    font-family: 'DM Sans', sans-serif !important;
    color: #e8edf5 !important;
    min-height: 100vh;
}

.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }

#title-bar {
    background: rgba(10,22,40,0.9);
    border-bottom: 1px solid rgba(52,152,219,0.2);
    padding: 16px 24px;
    display: flex;
    align-items: center;
    gap: 14px;
    border-radius: 12px 12px 0 0;
    margin-bottom: 20px;
}

.label-wrap label {
    color: #5b8db8 !important;
    font-size: 11px !important;
    letter-spacing: 1.2px !important;
    text-transform: uppercase !important;
    font-weight: 500 !important;
}

.gr-input, textarea, input[type=text] {
    background: rgba(10,22,40,0.7) !important;
    border: 1px solid rgba(52,152,219,0.15) !important;
    color: #c5d8eb !important;
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
}

.gr-button-primary {
    background: linear-gradient(135deg, #1a6fa8, #0d4f7e) !important;
    border: 1px solid rgba(52,152,219,0.3) !important;
    color: #e8f4fd !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    border-radius: 9px !important;
}

.gr-button-secondary {
    background: rgba(30,50,80,0.8) !important;
    border: 1px solid rgba(52,152,219,0.15) !important;
    color: #5b8db8 !important;
    border-radius: 9px !important;
}

footer { display: none !important; }
"""

with gr.Blocks(css=custom_css, title="MediVoice AI") as demo:

    gr.HTML("""
    <div id="title-bar">
      <div style="width:40px;height:40px;background:linear-gradient(135deg,#1a6fa8,#0d4f7e);
           border-radius:10px;display:flex;align-items:center;justify-content:center;
           font-size:20px;border:1px solid rgba(52,152,219,0.4);">🩺</div>
      <div>
        <div style="font-family:'Playfair Display',serif;font-size:20px;
             font-weight:600;color:#e8f4fd;">MediVoice AI</div>
        <div style="font-size:11px;color:#5b8db8;letter-spacing:1.5px;
             text-transform:uppercase;margin-top:2px;">Clinical Audio Diagnostics</div>
      </div>
      <div style="margin-left:auto;display:flex;align-items:center;gap:8px;">
        <div style="width:7px;height:7px;border-radius:50%;
             background:#27ae60;box-shadow:0 0 6px #27ae60;"></div>
        <span style="font-size:11px;color:#5b8db8;letter-spacing:0.8px;">System Online</span>
      </div>
    </div>
    """)

    with gr.Row():
        # ── LEFT: Audio Input ──
        with gr.Column(scale=1):
            gr.HTML('<div class="label-wrap"><label>🎙 Audio Input — WAV / MP3 / OGG / M4A</label></div>')
            audio_input = gr.Audio(
                type="filepath",
                label="",
                show_label=False
            )
            with gr.Row():
                clear_btn  = gr.Button("✕  Clear",          variant="secondary")
                submit_btn = gr.Button("▶  Analyse Audio",  variant="primary")

        # ── RIGHT: Core Results ──
        with gr.Column(scale=1):
            gr.HTML('<div class="label-wrap"><label>📋 Diagnostic Results</label></div>')
            transcription_out = gr.Textbox(
                label="Transcription",
                interactive=False,
                lines=4,
                placeholder="Awaiting audio input…"
            )
            prediction_out = gr.Textbox(
                label="Predicted Condition",
                interactive=False,
                placeholder="—"
            )

    # ── FULL WIDTH: Confidence bar + Clinical Recommendations (from HTML file) ──
    suggestion_out = gr.HTML(label="")

    # ── Wire buttons ──
    submit_btn.click(
        fn=process_audio,
        inputs=[audio_input],
        outputs=[transcription_out, prediction_out, suggestion_out]
    )

    clear_btn.click(
        fn=lambda: (None, "", "", ""),
        inputs=[],
        outputs=[audio_input, transcription_out, prediction_out, suggestion_out]
    )

demo.launch()
