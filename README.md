# 🎭 Deepfake Detection using CNN, LSTM & Hybrid CNN–LSTM

## 📌 Overview
This project focuses on detecting deepfake content using both **single-modality (audio/video)** and **multimodal (audio-visual)** approaches. The system evaluates and compares three architectures: CNN, LSTM, and a hybrid CNN–LSTM model.

The goal is to identify manipulated media by leveraging both **spatial (video)** and **temporal (audio)** features.

---

## 🚀 Key Highlights
- 🔍 Detects deepfake content from **audio and video**
- 🧠 Implements:
  - CNN (video/audio features)
  - LSTM (temporal audio patterns)
  - Hybrid CNN + LSTM (multimodal fusion)
- 🎯 Achieved **93% accuracy and F1-score** using multimodal learning
- 📊 Comparative analysis of single vs multimodal models
- 🛡️ Applications in **media verification & cybersecurity**

---

## 📂 Dataset
This project uses the **FakeAVCeleb dataset**, a large-scale benchmark for multimodal deepfake detection.

- ~25,000 fake videos and ~500 real videos
- Contains **tampered audio + video**
- Diverse scenarios (lighting, background, identities)
- Train-test split: **80% training / 20% testing**

---

## ⚙️ Methodology

### 🔹 Video Processing
- Extract frames using OpenCV
- Detect and crop faces
- Resize frames to **64×64**
- Sequence length: **60 frames per video**

### 🔹 Audio Processing
- Convert audio to **16kHz mono**
- Extract **MFCC features**
- Segment into **2-second windows**
- Resize to match CNN input format

### 🔹 Models Used
- **CNN** → Spatial feature extraction
- **LSTM** → Temporal sequence learning
- **CNN + LSTM** → Combined audio-visual fusion

---

## 📈 Results

| Model | Accuracy | F1 Score |
|------|---------|----------|
| Video-only CNN | 87% | 85% |
| Audio-only LSTM | 86% | 86% |
| **CNN + LSTM (Multimodal)** | **93%** | **93%** |

👉 Multimodal learning significantly outperforms single-modality approaches. :contentReference[oaicite:0]{index=0}

---

## 🧠 Model Architecture
- CNN layers for feature extraction (32 → 64 → 128 filters)
- LSTM with 128 units for sequence learning
- Fully connected layer + Softmax for classification

As shown in the workflow (see paper), the pipeline includes:
- Data preprocessing
- Feature extraction
- Model training
- Classification (Real vs Fake)

---
## 📁 Source Code (src)

All model implementations are available in the `src/` directory.

### ▶️ How to Run
1. Download the **FakeAVCeleb dataset** and place it in the project directory.
2. Navigate to the `src/` folder.
3. Run the individual Python files to train or evaluate each model.

### 📦 Models
All trained model files are available in the `Model/` folder.

---
👨‍💻 Author

Shreyash Patil
AI/ML Engineer

LinkedIn: https://www.linkedin.com/in/shreyash-avinash-patil/

