import torch
import pickle
import gradio as gr
import whisper
from transformers import AutoTokenizer, DistilBertForSequenceClassification
from huggingface_hub import hf_hub_download
import tempfile

# ─────────────────────────────────────────
# CATEGORY MAPS
# ─────────────────────────────────────────
CATEGORY = {
    "Heart hurts": "cardio", "Feeling dizzy": "neuro", "Blurry vision": "neuro",
    "Head ache": "neuro", "Ear ache": "neuro", "Cough": "respiratory",
    "Hard to breath": "respiratory", "Feeling cold": "respiratory",
    "Back pain": "musculo", "Joint pain": "musculo", "Knee pain": "musculo",
    "Muscle pain": "musculo", "Neck pain": "musculo", "Shoulder pain": "musculo",
    "Foot ache": "musculo", "Body feels weak": "general", "Internal pain": "general",
    "Emotional pain": "general", "Acne": "derma", "Skin issue": "derma",
    "Hair falling out": "derma", "Open wound": "injury", "Infected wound": "injury",
    "Injury from sports": "injury", "Stomach ache": "digestive"
}

CATEGORY_LABELS = {
    "cardio": "CARDIOLOGY", "neuro": "NEUROLOGY", "respiratory": "RESPIRATORY",
    "musculo": "MUSCULOSKELETAL", "general": "GENERAL MEDICINE",
    "derma": "DERMATOLOGY", "injury": "INJURY / TRAUMA",
    "digestive": "GASTROENTEROLOGY", "unknown": "UNCLASSIFIED"
}

def get_interpretation(label):
    cat = CATEGORY.get(label, "unknown")
    return {
        "cardio": "Cardiac symptom detected. Cardiovascular involvement likely — requires urgent evaluation.",
        "neuro": "Neurological or sensory symptom. Possible CNS involvement — evaluation recommended.",
        "respiratory": "Respiratory symptom detected. Monitor breathing patterns and oxygen levels.",
        "musculo": "Musculoskeletal symptom. Likely mechanical origin — rest and physiotherapy advised.",
        "general": "General systemic symptom. Possible systemic illness — monitor and consult if persistent.",
        "derma": "Dermatological condition affecting skin or hair. Topical evaluation recommended.",
        "injury": "Physical injury or wound detected. Assess wound condition and infection risk.",
        "digestive": "Gastrointestinal symptom. Monitor diet and hydration; consult if persistent.",
    }.get(cat, "General symptoms observed — further evaluation recommended.")

def get_triage(label):
    if label in ("Heart hurts", "Hard to breath"):
        return "CRITICAL", "#ff2d2d", "#1a0000"
    if label in ("Blurry vision", "Feeling dizzy", "Internal pain"):
        return "HIGH", "#ff8c00", "#1a0e00"
    if label in ("Infected wound", "Body feels weak", "Head ache"):
        return "MEDIUM", "#f5a623", "#1a1400"
    return "LOW", "#1a3fff", "#00061a"

def get_recommendation(severity):
    return {
        "CRITICAL": "Seek emergency care immediately.",
        "HIGH": "Consult a physician as soon as possible.",
        "MEDIUM": "Schedule a medical consultation within 24–48 hours.",
        "LOW": "Condition appears low priority. Routine follow-up is sufficient.",
    }[severity]


# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
MODEL_PATH = "Ishitaagrawal03/medical"
print("Loading Whisper...")
whisper_model = whisper.load_model("base")
print("Loading BERT...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
bert_model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
bert_model.eval()
print("Loading label encoder...")
label_path = hf_hub_download(repo_id=MODEL_PATH, filename="label_encoder.pkl")
with open(label_path, "rb") as f:
    label_encoder = pickle.load(f)
print("All models ready.")


# ─────────────────────────────────────────
# HTML COMPONENTS
# ─────────────────────────────────────────

def _transcript_html(text):
    """Single compact bar — text + metadata on one line."""
    return f"""
<div style="background:#ffffff;border:1px solid #dde4ed;border-radius:3px;overflow:hidden;font-family:'DM Mono',monospace;">
  <div style="background:#1c2535;padding:8px 14px;">
    <span style="font-size:9px;color:#b0c4d8;letter-spacing:0.18em;">TRANSCRIPTION</span>
  </div>
  <div style="padding:12px 14px;">
    <div style="display:flex;align-items:center;gap:12px;">
      <div style="width:3px;height:38px;background:#1a3fff;border-radius:1px;flex-shrink:0;"></div>
      <div style="flex:1;font-size:13px;color:#0a0e17;line-height:1.5;">"{text}"</div>
      <div style="display:flex;flex-direction:column;align-items:flex-end;gap:3px;flex-shrink:0;">
        <span style="font-size:9px;color:#7a94b0;letter-spacing:0.1em;white-space:nowrap;">HIGH CONFIDENCE</span>
        <span style="font-size:9px;color:#4a5e78;letter-spacing:0.1em;">EN</span>
      </div>
    </div>
  </div>
</div>"""


def _predictions_html(preds):
    """Top-3: primary large, 2 secondaries as compact rows."""
    if not preds:
        return '<div style="background:#0a0e17;border-radius:3px;padding:24px 14px;text-align:center;font-family:monospace;"><span style="color:#2e3d54;font-size:10px;letter-spacing:0.15em;">—</span></div>'

    primary_label, primary_score = preds[0]
    primary_pct = round(primary_score * 100, 1)
    primary_cat = CATEGORY_LABELS.get(CATEGORY.get(primary_label, "unknown"), "UNCLASSIFIED")

    secondary_rows = ""
    for label, score in preds[1:]:
        pct = round(score * 100, 1)
        secondary_rows += f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
             padding:5px 0;border-bottom:1px solid #111827;">
          <span style="font-size:11px;color:#b0c4d8;">{label}</span>
          <span style="font-size:11px;color:#4a5e78;">{pct}%</span>
        </div>"""

    return f"""
<div style="background:#0a0e17;border-radius:3px;overflow:hidden;font-family:'DM Mono',monospace;">
  <div style="padding:8px 14px;border-bottom:1px solid #1c2535;">
    <span style="font-size:9px;color:#4a5e78;letter-spacing:0.18em;">PREDICTIONS</span>
  </div>
  <div style="padding:14px;">
    <div style="font-size:9px;color:#2e3d54;letter-spacing:0.16em;margin-bottom:6px;">PRIMARY</div>
    <div style="font-family:'Syne',sans-serif;font-size:20px;font-weight:800;color:#ffffff;margin-bottom:3px;">{primary_label}</div>
    <div style="display:flex;align-items:baseline;gap:3px;margin-bottom:8px;">
      <span style="font-size:26px;font-weight:800;color:#1a3fff;font-family:'Syne',sans-serif;">{primary_pct}</span>
      <span style="font-size:12px;color:#4a5e78;">%</span>
    </div>
    <div style="background:#1c2535;height:3px;border-radius:1px;margin-bottom:8px;">
      <div style="width:{primary_pct}%;height:100%;background:#1a3fff;border-radius:1px;"></div>
    </div>
    <span style="display:inline-block;background:#0f1a2e;border:1px solid #2e3d54;border-radius:2px;
         padding:2px 8px;font-size:9px;color:#7a94b0;letter-spacing:0.16em;margin-bottom:14px;">{primary_cat}</span>
    <div style="border-top:1px solid #1c2535;padding-top:10px;">
      <div style="font-size:9px;color:#2e3d54;letter-spacing:0.16em;margin-bottom:7px;">ALSO DETECTED</div>
      {secondary_rows}
    </div>
  </div>
</div>"""


def _report_html(text, primary_label, primary_score, interpretation,
                 severity, sev_color, sev_bg, recommendation):
    cat_key = CATEGORY.get(primary_label, "unknown")
    cat_display = CATEGORY_LABELS.get(cat_key, "UNCLASSIFIED").split()[0].capitalize()
    pct = round(primary_score * 100, 1)

    return f"""
<div style="background:#ffffff;border:1px solid #dde4ed;border-radius:3px;overflow:hidden;font-family:'DM Mono',monospace;">
  <div style="background:#1c2535;padding:8px 14px;display:flex;align-items:center;justify-content:space-between;">
    <span style="font-size:9px;color:#b0c4d8;letter-spacing:0.18em;">CLINICAL REPORT</span>
    <span style="font-size:9px;color:{sev_color};letter-spacing:0.14em;">● {severity} PRIORITY</span>
  </div>
  <div style="padding:14px;">

    <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:14px;">
      <div style="background:#f0f3f7;border-radius:2px;padding:11px;">
        <div style="font-size:9px;color:#7a94b0;letter-spacing:0.16em;margin-bottom:3px;">PRIMARY SYMPTOM</div>
        <div style="font-size:14px;font-weight:700;color:#0a0e17;font-family:'Syne',sans-serif;">{primary_label}</div>
        <div style="font-size:9px;color:#1a3fff;margin-top:2px;">{pct}% confidence</div>
      </div>
      <div style="background:#f0f3f7;border-radius:2px;padding:11px;">
        <div style="font-size:9px;color:#7a94b0;letter-spacing:0.16em;margin-bottom:3px;">BODY SYSTEM</div>
        <div style="font-size:14px;font-weight:700;color:#0a0e17;font-family:'Syne',sans-serif;">{cat_display}</div>
        <div style="font-size:9px;color:#7a94b0;margin-top:2px;">Category</div>
      </div>
      <div style="background:{sev_bg};border:1px solid {sev_color}33;border-radius:2px;padding:11px;">
        <div style="font-size:9px;color:{sev_color}77;letter-spacing:0.16em;margin-bottom:3px;">TRIAGE</div>
        <div style="font-size:14px;font-weight:700;color:{sev_color};font-family:'Syne',sans-serif;">{severity}</div>
        <div style="font-size:9px;color:{sev_color}77;margin-top:2px;">Priority level</div>
      </div>
    </div>

    <div style="border-top:1px solid #dde4ed;padding:11px 0;">
      <div style="font-size:9px;color:#7a94b0;letter-spacing:0.16em;margin-bottom:5px;">PATIENT STATEMENT</div>
      <div style="font-size:11px;color:#1c2535;line-height:1.7;border-left:3px solid #dde4ed;
           padding-left:10px;font-style:italic;">"{text}"</div>
    </div>

    <div style="border-top:1px solid #dde4ed;padding:11px 0;">
      <div style="font-size:9px;color:#7a94b0;letter-spacing:0.16em;margin-bottom:5px;">CLINICAL INTERPRETATION</div>
      <div style="font-size:11px;color:#1c2535;line-height:1.7;">{interpretation}</div>
    </div>

    <div style="border-top:1px solid #dde4ed;padding-top:11px;">
      <div style="background:#f0f3f7;border:1px solid #dde4ed;border-radius:2px;padding:12px;
           display:flex;justify-content:space-between;align-items:center;">
        <div>
          <div style="font-size:9px;color:#7a94b0;letter-spacing:0.16em;margin-bottom:3px;">RECOMMENDATION</div>
          <div style="font-size:11px;color:#0a0e17;line-height:1.6;">{recommendation}</div>
        </div>
        <div style="width:30px;height:30px;border-radius:50%;border:2px solid {sev_color};
             display:flex;align-items:center;justify-content:center;flex-shrink:0;
             margin-left:12px;font-size:13px;color:{sev_color};">{"!" if severity == "CRITICAL" else "✓"}</div>
      </div>
    </div>

  </div>
</div>"""


# ─────────────────────────────────────────
# EMPTY STATES
# ─────────────────────────────────────────
_EMPTY_TX = _transcript_html("Awaiting voice input...")
_EMPTY_PRED = '<div style="background:#0a0e17;border-radius:3px;padding:24px 14px;text-align:center;font-family:monospace;"><span style="color:#2e3d54;font-size:10px;letter-spacing:0.15em;">—</span></div>'
_EMPTY_REP = '<div style="background:#ffffff;border:1px solid #dde4ed;border-radius:3px;padding:36px;text-align:center;font-family:monospace;"><div style="font-size:20px;color:#dde4ed;margin-bottom:6px;">⊕</div><span style="color:#b0c4d8;font-size:9px;letter-spacing:0.16em;">RUN ANALYSIS TO GENERATE REPORT</span></div>'


# ─────────────────────────────────────────
# PROCESS FUNCTION
# ─────────────────────────────────────────
def process_audio(audio):
    if audio is None:
        return _EMPTY_TX, _EMPTY_PRED, _EMPTY_REP, ""

    result = whisper_model.transcribe(audio)
    text = result["text"].strip()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = bert_model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)[0]
    topk = torch.topk(probs, k=3)
    top_labels = label_encoder.inverse_transform(topk.indices.tolist())
    top_scores = topk.values.tolist()

    preds = list(zip(top_labels, top_scores))          # top-3 for predictions panel
    primary_label, primary_score = preds[0]            # top-1 only for report

    interpretation = get_interpretation(primary_label)
    severity, sev_color, sev_bg = get_triage(primary_label)
    recommendation = get_recommendation(severity)

    plain = (
        f"MEDIVOICE AI — PATIENT VOICE REPORT\n"
        f"=====================================\n"
        f"TRANSCRIPTION  : {text}\n"
        f"PRIMARY SYMPTOM: {primary_label}  ({round(primary_score*100,1)}%)\n"
        f"BODY SYSTEM    : {CATEGORY_LABELS.get(CATEGORY.get(primary_label,'unknown'),'UNCLASSIFIED')}\n"
        f"TRIAGE LEVEL   : {severity}\n\n"
        f"INTERPRETATION : {interpretation}\n\n"
        f"RECOMMENDATION : {recommendation}\n\n"
        f"ALL PREDICTIONS: {', '.join([f'{l} ({round(s*100,1)}%)' for l,s in preds])}\n"
    )

    return (
        _transcript_html(text),
        _predictions_html(preds),
        _report_html(text, primary_label, primary_score, interpretation,
                     severity, sev_color, sev_bg, recommendation),
        plain
    )


def download_report(report_text):
    if not report_text:
        return None
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode="w", encoding="utf-8")
    f.write(report_text)
    f.close()
    return f.name


# ─────────────────────────────────────────
# CSS
# ─────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@700;800&display=swap');

body, .gradio-container { background: #f0f3f7 !important; font-family: 'DM Mono', monospace !important; }
footer { display: none !important; }

.block > label {
  color: #7a94b0 !important; font-size: 9px !important;
  letter-spacing: 0.18em !important; font-family: 'DM Mono', monospace !important;
  text-transform: uppercase !important;
}
.audio-container, .waveform-container {
  background: #ffffff !important; border: 1px solid #dde4ed !important; border-radius: 3px !important;
}
button.primary {
  background: #0a0e17 !important; border: none !important; border-radius: 2px !important;
  color: #ffffff !important; font-family: 'DM Mono', monospace !important;
  font-size: 10px !important; letter-spacing: 0.2em !important; padding: 14px 28px !important;
  transition: background 0.2s !important;
}
button.primary:hover { background: #1a3fff !important; }
button.secondary {
  background: none !important; border: 1px solid #dde4ed !important; border-radius: 2px !important;
  color: #4a5e78 !important; font-family: 'DM Mono', monospace !important;
  font-size: 9px !important; letter-spacing: 0.14em !important; padding: 11px 18px !important;
  transition: all 0.2s !important;
}
button.secondary:hover { border-color: #0a0e17 !important; color: #0a0e17 !important; }
.output-html { background: transparent !important; border: none !important; padding: 0 !important; }
.file-preview { background: #ffffff !important; border: 1px dashed #dde4ed !important; border-radius: 3px !important; }
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #f0f3f7; }
::-webkit-scrollbar-thumb { background: #dde4ed; border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: #1a3fff; }
"""

# ─────────────────────────────────────────
# LAYOUT SNIPPETS
# ─────────────────────────────────────────
HEADER = """
<div style="background:#0a0e17;height:44px;display:flex;align-items:center;justify-content:space-between;
     padding:0 22px;margin:-8px -8px 0;">
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="width:7px;height:7px;background:#00c896;border-radius:50%;"></div>
    <span style="font-family:'Syne',sans-serif;font-size:13px;color:#fff;font-weight:800;letter-spacing:0.04em;">MEDIVOICE</span>
    <span style="color:#2e3d54;font-size:10px;letter-spacing:0.1em;">/ CLINICAL AI</span>
  </div>
  <span style="font-size:9px;color:#00c896;letter-spacing:0.12em;">● SYSTEM READY</span>
</div>
<div style="background:#0a0e17;padding:28px 22px 24px;border-bottom:3px solid #1a3fff;margin:0 -8px;">
  <div style="font-size:9px;color:#2e3d54;letter-spacing:0.28em;margin-bottom:8px;font-family:'DM Mono',monospace;">
    PATIENT VOICE ANALYSIS SYSTEM</div>
  <h1 style="font-family:'Syne',sans-serif;font-size:36px;font-weight:800;color:#fff;
       line-height:1;letter-spacing:-0.02em;margin:0;">
    Clinical <span style="color:#1a3fff;">Voice</span> Assistant
  </h1>
  <p style="font-size:9px;color:#2e3d54;margin-top:8px;letter-spacing:0.14em;font-family:'DM Mono',monospace;">
    SPEAK YOUR SYMPTOMS — AI ANALYSES — INSTANT TRIAGE</p>
</div>
"""

FOOTER = """
<div style="border-top:1px solid #dde4ed;padding:10px 22px;margin:4px -8px -8px;
     display:flex;justify-content:space-between;">
  <span style="font-size:9px;color:#b0c4d8;letter-spacing:0.16em;font-family:'DM Mono',monospace;">
    MEDIVOICE AI · FOR CLINICAL REFERENCE ONLY · NOT A DIAGNOSTIC TOOL
  </span>
  <span style="font-size:9px;color:#dde4ed;font-family:'DM Mono',monospace;">v3.2</span>
</div>
"""

def _sec(n, label):
    return f'<div style="font-family:\'DM Mono\',monospace;font-size:9px;color:#7a94b0;letter-spacing:0.28em;padding:4px 0 7px;">{n} / {label}</div>'


# ─────────────────────────────────────────
# GRADIO APP
# ─────────────────────────────────────────
with gr.Blocks(title="MediVoice AI", css=CSS, theme=gr.themes.Base()) as demo:

    gr.HTML(HEADER)

    with gr.Column():

        # 01 VOICE INPUT
        gr.HTML(_sec("01", "VOICE INPUT"))
        audio_input = gr.Audio(type="filepath", label="Record or upload patient audio")
        gr.HTML('<div style="height:8px;"></div>')
        btn = gr.Button("▶  ANALYSE AUDIO", variant="primary")

        gr.HTML('<div style="height:16px;"></div>')

        # 02 RESULTS
        gr.HTML(_sec("02", "ANALYSIS RESULTS"))

        # Transcript — full width, single compact line
        transcription_out = gr.HTML(value=_EMPTY_TX)

        gr.HTML('<div style="height:10px;"></div>')

        # Predictions + Report — side by side, no gap between them and transcript
        with gr.Row(equal_height=True):
            with gr.Column(scale=2):
                prediction_out = gr.HTML(value=_EMPTY_PRED)
            with gr.Column(scale=3):
                report_out = gr.HTML(value=_EMPTY_REP)

        report_raw = gr.State()

        gr.HTML('<div style="height:16px;"></div>')

        # 03 EXPORT
        gr.HTML(_sec("03", "EXPORT"))
        with gr.Row():
            download_btn = gr.Button("↓  DOWNLOAD REPORT (.TXT)", variant="secondary", scale=1)
            gr.HTML('<div style="flex:2;"></div>')
        download_file = gr.File(label="Saved report file")

    gr.HTML(FOOTER)

    btn.click(
        fn=process_audio,
        inputs=audio_input,
        outputs=[transcription_out, prediction_out, report_out, report_raw]
    )
    download_btn.click(fn=download_report, inputs=report_raw, outputs=download_file)

demo.launch()