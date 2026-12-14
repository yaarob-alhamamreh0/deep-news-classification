# 🌐 AI-Powered News Topic Classification & Neural Comparison Web App

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/Tailwind_CSS-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white" />
  <img src="https://img.shields.io/badge/Chart.js-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/github/stars/yaarob-alhamamreh0/deep-news-classification?style=flat-square&color=gold" />
  <img src="https://img.shields.io/github/forks/yaarob-alhamamreh0/deep-news-classification?style=flat-square&color=blue" />
  <img src="https://img.shields.io/github/last-commit/yaarob-alhamamreh0/deep-news-classification?style=flat-square&color=brightgreen" />
  <img src="https://img.shields.io/github/repo-size/yaarob-alhamamreh0/deep-news-classification?style=flat-square&color=purple" />
</p>

An enterprise-grade, end-to-end Natural Language Processing (NLP) web application designed to classify unstructured news headlines and articles into four primary categories: **World 🌍**, **Sports ⚽**, **Business 💼**, and **Sci/Tech 🚀**. 

The system features a **Dual-Engine Inference Architecture** that benchmarks a custom-trained **Bidirectional LSTM** against a pretrained **DistilBERT Transformer (Zero-Shot Classification)** in real-time, served via an asynchronous **FastAPI** backend and an interactive **Tailwind CSS + Chart.js** dashboard.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Dual-Engine Model Architecture](#-dual-engine-model-architecture)
- [Dataset Details](#-dataset-details)
- [Performance & Benchmark](#-performance--benchmark)
- [Project Structure](#-project-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Author](#-author)

---

## 🔍 Project Overview
Manual triage and sorting of high-volume digital news streams are resource-intensive. This project delivers an automated NLP pipeline that captures nuanced contextual semantics from raw text[cite: 1]. By deploying both recurrent architectures (Bi-LSTM) and modern attention-based models (Transformers), the platform allows engineers and researchers to compare inference speed, confidence calibration, and class distributions side-by-side.

---

## ✨ Key Features
- **Dual-Model Inference Engine:** Real-time side-by-side prediction comparing custom **Bi-LSTM** with Hugging Face **DistilBERT Transformer**.
- **Asynchronous REST API:** Built with **FastAPI** and Pydantic schemas for sub-millisecond route handling and high concurrency.
- **Glassmorphism Web Dashboard:** Fully responsive frontend using **Tailwind CSS**, dynamic model cards, instant sample presets, and comparative probability bar charts powered by **Chart.js**.
- **Robust NLP Pipeline:** Word tokenization (20,000 vocabulary limit), fixed-length sequence truncation/padding (120 tokens), and native NumPy fallback support[cite: 1].

---


## 🧠 Dual-Engine Model Architecture

### 1. Custom Bidirectional LSTM Network

Raw Text Input
│
▼
[Tokenizer & Padding] (maxlen = 120, vocab_size = 20,000)
│
▼
[Embedding Layer] (128-dimensional dense representation)
│
▼
[Bidirectional LSTM Layer (64 units)] (Captures temporal context in both directions)
│
▼
[Global Max Pooling 1D] (Extracts most salient semantic activations)
│
▼
[Dropout (0.5) & Dense (64, ReLU) & Dropout (0.3)] (Regularization against overfitting)
│
▼
[Dense Output Layer (4 units, Softmax)] ──► Predicted Class & Probabilities


### 2. Zero-Shot DistilBERT Transformer Pipeline
- **Base Checkpoint:** `typeform/distilbert-base-uncased-mnli`
- **Mechanism:** Cross-entropy sequence classification against dynamic candidate labels (`World News`, `Sports`, `Business & Finance`, `Science & Technology`).

---

## 📊 Dataset Details
Trained and evaluated on the benchmark **AG News Dataset** (`SetFit/ag_news` via Hugging Face):
- **Training Samples:** 120,000 (30,000 per class — perfectly balanced)
- **Testing Samples:** 7,600
- **Target Classes:**
  1. `World 🌍` (Index 0)[cite: 1]
  2. `Sports ⚽` (Index 1)[cite: 1]
  3. `Business 💼` (Index 2)[cite: 1]
  4. `Sci/Tech 🚀` (Index 3)[cite: 1]

---

## 📈 Performance & Benchmark
- **Bi-LSTM Test Accuracy:** `~92.0%`
- **Top Class Performance:** `Sports` (F1-score `> 97%` due to distinct lexical cues)[cite: 1].
- **Convergence:** Monitored via `EarlyStopping` on `val_loss`, halting at peak generalization without overfitting[cite: 1].

---

## 📁 Project Structure

```text
deep-news-classification/
├── backend/
│   ├── app.py                # FastAPI server & static file mounting
│   ├── model_service.py      # Dual-engine inference service (Bi-LSTM + Transformer)
│   ├── __init__.py
│   └── requirements.txt      # Python dependencies
├── frontend/
│   └── index.html            # Tailwind CSS + Chart.js modern dark UI
├── models/
│   ├── ag_news_model.keras   # Serialized Bi-LSTM deep learning weights
│   └── tokenizer.pkl         # Keras Tokenizer vocabulary dictionary
├── proj.ipynb                # Jupyter notebook for training, EDA & evaluation
├── requirements.txt          # Global project dependencies
└── README.md                 # Project documentation
```

Set Up Environment
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate


Run the Web Application
Open your browser at http://127.0.0.1:8000 to access the dashboard.

## 👨‍💻 Author
Yaarob Alhamamreh

GitHub: @yaarob-alhamamreh0

[cite: 1]

Focus: Artificial Intelligence, Deep Learning & Autonomous Agent Engineering

