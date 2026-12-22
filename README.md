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
- Split: **70% train / 15% validation / 15% test** (stratified, `random_state=42`)

---

## ⚙️ Methodology

### 🔹 Video Processing
- Extract 60 evenly spaced frames per video using OpenCV
- Resize frames to **64×64** (the code in this repo does not detect or crop faces)
- Sequence length: **60 frames per video**

### 🔹 Audio Processing
- Convert audio to **16kHz mono**
- Extract **MFCC features**
- Convert each clip's MFCCs into a **64×64×3 image** for the CNN/LSTM input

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

👉 Multimodal learning significantly outperforms single-modality approaches. 

---

## 🧠 Model Architecture
Fusion model (`src/Fusion_Model.ipynb`):
- Video branch: TimeDistributed CNN (32 → 64 filters) followed by an LSTM with 64 units
- Audio branch: CNN (32 → 64 filters) on the MFCC image
- Both branches are concatenated, then Dense layers and a Softmax output

The audio-only LSTM uses 128 and 64 units; the video-only CNN looks at the middle frame only.

As shown in the workflow (see paper), the pipeline includes:
- Data preprocessing
- Feature extraction
- Model training
- Classification (Real vs Fake)

---
## 📁 Source Code (src)

All model implementations are available in the `src/` directory.

### ▶️ How to Run
1. Install dependencies: `pip install -r requirements.txt`, plus [ffmpeg](https://ffmpeg.org/) on your system.
2. Download the **FakeAVCeleb dataset** and point to it: `export FAKEAVCELEB_PATH=/path/to/fakeavceleb`.
3. In `src/`, open the notebooks in Jupyter and run them in this order: `Video_Preprocessing`, `Audio_Preprocessing`, then the model notebooks (`Cnn_Video`, `Lstm_Video`, `Cnn_Audio`, `Lstm_audio`, `Fusion_Model`).

### 📦 Models
Trained model files are in `src/Model/` and stored with **Git LFS** (run `git lfs pull` after cloning).

### ⚠️ Evaluation notes and known gaps
- The notebooks build a **balanced subset**: one real and one fake video per identity (the audio notebook caps each class at 200 clips). That makes the dataset small, so the test set is small too and a single clip moves the score by roughly 1–2 points. Treat the table above as indicative, not as a benchmark.
- The split is random per clip and not grouped by person, so the same identity can appear in train and test.
- The single-modality notebooks print a `classification_report` on the test split. **The fusion notebook does not yet include its own test evaluation or the code that aligns video and audio samples** (see the note at the top of `Fusion_Model.ipynb`).
- Audio clips are sampled with an unseeded `random.shuffle`, so reruns can differ.

---
👨‍💻 Author

Shreyash Patil
AI/ML Engineer

LinkedIn: https://www.linkedin.com/in/shreyash-avinash-patil/

