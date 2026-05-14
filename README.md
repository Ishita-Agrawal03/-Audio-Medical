# 🩺 AI Medical Speech Assistant

### Intelligent Disease Prediction & Medical Report Generation from Voice Input

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge\&logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-AI-green?style=for-the-badge)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=for-the-badge)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange?style=for-the-badge)
![Whisper](https://img.shields.io/badge/OpenAI-Whisper-red?style=for-the-badge)

---

# 📌 Project Overview

AI Medical Speech Assistant is an intelligent healthcare support system that converts a patient’s speech into medical insights using Artificial Intelligence and Natural Language Processing (NLP).

The system listens to a patient's symptoms through voice input, converts speech into text using OpenAI Whisper, analyzes the symptoms using Machine Learning and DistilBERT, predicts the most probable disease, and generates a medical-style report with causes, precautions, and recommendations.

This project simulates the role of a hospital assistant who initially interacts with patients before forwarding the information to doctors.

---

# 🌐 Live Demo

🚀 Try the deployed application here:

https://huggingface.co/spaces/Ishitaagrawal03/Audio-Medical

---

# 🚀 Key Features

✅ Speech-to-Text using OpenAI Whisper

✅ AI-powered Disease Prediction

✅ NLP-based Symptom Understanding

✅ DistilBERT Transformer Integration

✅ Interactive Gradio Web Interface

✅ Medical Knowledge Base Support

✅ Top Disease Prediction with Confidence Score

✅ Automated Medical Report Generation

✅ Share & Download Report Feature

✅ Real-time Prediction System

✅ Lightweight & Deployable AI Application

---

# 🧠 Problem Statement

In hospitals and clinics, patients often first interact with junior medical staff who manually collect symptoms before consulting a doctor. This process can be time-consuming and inefficient.

This project automates that preliminary interaction using AI by:

* Listening to patient symptoms
* Understanding medical context
* Predicting possible diseases
* Generating structured reports

The goal is to support faster preliminary diagnosis, improve healthcare accessibility, and assist telemedicine systems.

---

# 💡 Proposed Solution

The system acts as an AI-powered healthcare assistant that performs:

1. Voice Input Collection
2. Speech Recognition
3. Symptom Extraction
4. Disease Classification
5. Medical Report Generation

This reduces manual workload and provides quick preliminary insights for both patients and healthcare professionals.

---

# 🏗️ System Architecture

```text
Patient Voice Input
        ↓
OpenAI Whisper (Speech-to-Text)
        ↓
Text Preprocessing
        ↓
DistilBERT / ML Model
        ↓
Disease Prediction
        ↓
Medical Knowledge Base
        ↓
Report Generation
        ↓
Gradio Web Interface
```

---

# 🔬 Technologies Used

| Technology       | Purpose                      |
| ---------------- | ---------------------------- |
| Python           | Core Programming             |
| OpenAI Whisper   | Speech Recognition           |
| DistilBERT       | NLP & Disease Classification |
| Transformers     | Deep Learning Models         |
| Scikit-learn     | Machine Learning             |
| Gradio           | Frontend Interface           |
| Hugging Face Hub | Model Hosting                |
| PyTorch          | Deep Learning Framework      |

---

# 🤖 Machine Learning Journey

## 1️⃣ Logistic Regression

Initially, Logistic Regression was used because:

* Simple and lightweight
* Fast training
* Good baseline model
* Works well on smaller datasets

### Limitations

* Could not understand sentence meaning
* Failed on complex symptom descriptions
* Limited contextual understanding

---

## 2️⃣ Random Forest

Then Random Forest was tested because:

* Better feature handling
* Improved classification performance
* Handles non-linearity better

### Limitations

* Still depended heavily on manual text preprocessing
* Could not fully capture semantic meaning
* Less effective for natural language understanding

---

## 3️⃣ DistilBERT (Final Model)

Finally, DistilBERT was selected because:

* Understands context and sentence meaning
* Pretrained transformer model
* Better NLP performance
* High accuracy in symptom classification
* Lightweight compared to full BERT

### Why DistilBERT?

DistilBERT is a compressed version of BERT that retains most of BERT’s performance while being:

* Faster
* Smaller
* More efficient
* Easier to deploy

It understands relationships between words and captures medical symptom context effectively.

---

# 🧠 How DistilBERT Works

DistilBERT processes text using transformer encoder layers.

### Workflow:

1. Tokenization
   Converts text into tokens

2. Embedding Layer
   Converts tokens into vectors

3. Self-Attention Mechanism
   Understands relationships between words

4. Transformer Layers
   Extracts contextual meaning

5. Classification Head
   Predicts the disease category

---

# 🎤 Speech Recognition using Whisper

OpenAI Whisper is used to convert patient speech into text.

### Why Whisper?

* High speech recognition accuracy
* Handles different accents
* Supports noisy audio
* Easy integration with Python

### Workflow

```text
Voice Input → Whisper Model → Transcribed Text
```

---

# 📊 Dataset

The dataset contains:

* Disease names
* Symptom descriptions
* Medical conditions
* Patient symptom text

### Preprocessing Steps

* Text Cleaning
* Lowercasing
* Tokenization
* Label Encoding
* Train-Test Split

---

# 🏋️ Model Training

### Training Pipeline

```python
Tokenization → Embedding → Fine-Tuning → Classification
```

### Training Features

* Transformer Fine-Tuning
* AdamW Optimizer
* Attention Masks
* Batch Processing
* Evaluation Metrics

---

# 📈 Evaluation Metrics

| Metric    | Purpose                            |
| --------- | ---------------------------------- |
| Accuracy  | Overall correctness                |
| Precision | Correct positive predictions       |
| Recall    | Ability to find actual positives   |
| F1 Score  | Balance between precision & recall |

---

# 🖥️ User Interface

The project uses Gradio to create an interactive healthcare web application.

### Interface Features

* Voice Recording
* Disease Prediction
* Confidence Score
* Medical Report
* Download Option
* Share Feature

---

# 📋 Sample Workflow

### Step 1

Patient speaks symptoms:

> “I have fever, headache, and body pain.”

### Step 2

Whisper converts speech to text.

### Step 3

DistilBERT analyzes the symptoms.

### Step 4

System predicts:

> Dengue / Viral Fever

### Step 5

Medical report is generated automatically.

---

# 📄 Generated Medical Report Includes

* Predicted Disease
* Confidence Score
* Symptoms
* Possible Causes
* Recommended Precautions
* Suggested Remedies

---

# 🌍 Real-World Applications

## 🏥 Healthcare Assistance

Supports preliminary patient screening.

## 🌐 Telemedicine

Helps remote healthcare systems.

## 📱 Smart Health Apps

Can be integrated into mobile healthcare applications.

## 🚑 Early Triage Systems

Assists hospitals in managing patient flow.

---

# 🔥 Project Highlights

* Combines AI + Healthcare + NLP
* Real-time speech-based disease prediction
* Transformer-based medical text understanding
* Practical healthcare use case
* Deployable AI web application

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/your-username/AI-Medical-Speech-Assistant.git
```

## Navigate to Folder

```bash
cd AI-Medical-Speech-Assistant
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Application

```bash
python app.py
```

---

# ▶️ Launch Gradio Interface

```python
demo.launch()
```

---

🚀 Deployment

This project is deployed on Hugging Face Spaces using Gradio for creating an interactive AI-powered healthcare interface.

🌐 Deployment Platform
Hugging Face Spaces
Gradio Framework

🔥 Deployment Features
Real-time speech-to-text processing
AI-powered disease prediction
Browser-based accessibility
Publicly shareable interface
Lightweight deployment

📌 Deployment Workflow
User Voice Input
       ↓
Whisper Speech Recognition
       ↓
DistilBERT Disease Prediction
       ↓
Medical Report Generation
       ↓
Gradio Interface
       ↓
Hugging Face Spaces

# 📂 Project Structure

```text

AI-Medical-Speech-Assistant/
│
├── .gitattributes
├── README.md
├── app.py
├── config.json
├── label_encoder.pkl
├── model.safetensors
├── requirements.txt
├── tokenizer.json
└── tokenizer_config.json
```

---

# 🔮 Future Improvements

* Multi-language Support
* Doctor Recommendation System
* Cloud Deployment
* Patient History Tracking
* Medical Chatbot Integration
* OCR-based Prescription Reading
* Real-time Hospital Integration
* Advanced Disease Severity Analysis

---

# 🛡️ Limitations

* Not a replacement for professional doctors
* Depends on dataset quality
* Limited disease categories
* Predictions may vary for complex cases

---

# 👨‍💻 Author

Ishita Agrawal

---

# ⭐ Conclusion

AI Medical Speech Assistant demonstrates how Artificial Intelligence, Speech Recognition, and NLP can work together to improve preliminary healthcare assistance.

By combining Whisper and DistilBERT, the system provides intelligent symptom understanding, disease prediction, and automated report generation in a user-friendly interface.

This project showcases practical AI implementation in healthcare and highlights the future potential of AI-assisted medical systems.

---

# 📬 Contact

If you like this project, feel free to ⭐ the repository and connect with me.

```text
Email: ishitaagrawal2303@gmail.com
LinkedIn: www.linkedin.com/in/ishita-agrawal-5b96bb24a

```
