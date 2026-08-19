# 🌐 AI-Powered News Topic Classification using Bidirectional LSTM

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
![Git](https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter_Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

An end-to-end Deep Learning and Natural Language Processing (NLP) system designed to automatically classify unstructured news headlines and articles into four predefined categories: **World**, **Sports**, **Business**, and **Sci/Tech**. The project features a trained **Bidirectional LSTM** architecture and an interactive, real-time web application built with **Streamlit** and **Plotly**.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Model Architecture & Pipeline](#-model-architecture--pipeline)
- [Dataset Details](#-dataset-details)
- [Performance & Results](#-performance--results)
- [Project Structure](#-project-structure)
- [Web Application Demo](#-web-application-demo)
- [Author](#-author)

---

## 🔍 Project Overview
Daily news streams generate millions of unstructured text articles across diverse subjects. Automating the classification process enables fast topic filtering, content aggregation, and sentiment insights. This project utilizes deep sequential learning (Bidirectional LSTM) to capture semantic and bidirectional contextual cues in texts, achieving high generalization and classification accuracy.

---

## ✨ Key Features
- **Bidirectional Sequential Modeling:** Reads text forward and backward to capture rich bidirectional context.
- **Custom NLP Pipeline:** Includes lowercasing, sequence tokenization (vocabulary size: 20,000 words), and uniform padding/truncating (max length: 120 words).
- **Interactive Web Interface:** Streamlit UI with Glassmorphism styling, real-time probability charts powered by Plotly, and dynamic category visual feedback.
- **Optimized Model Training:** Incorporates Early Stopping and Dropout regularization to prevent overfitting.

---

## 🧠 Model Architecture & Pipeline

Raw Text Article
│
▼
[Tokenizer & Padding] (maxlen = 120, vocab_size = 20,000)
│
▼
[Embedding Layer] (128-dimensional dense representations)
│
▼
[Bidirectional LSTM] (Captures bidirectional sequential dependencies)
│
▼
[Global Max Pooling 1D] (Extracts dominant text features)
│
▼
[Dropout Layers (0.5 & 0.3)] (Prevents overfitting & boosts generalization)
│
▼
[Dense Output Layer] (Softmax activation over 4 classes)

- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Regularization:** Dropout + EarlyStopping (monitoring `val_loss`)

---

## 📊 Dataset Details
The model is trained on the benchmark **AG News Dataset** (`SetFit/ag_news` via Hugging Face):
- **Training Set:** 120,000 samples (30,000 per class — perfectly balanced)
- **Testing Set:** 7,600 samples
- **Classes:**
  1. `World 🌍`
  2. `Sports ⚽`
  3. `Business 💼`
  4. `Sci/Tech 🚀`

---

## 📈 Performance & Results
- **Overall Test Accuracy:** `~92%`
- **Top Performing Class:** `Sports` (achieving over `97%` F1-Score)
- **Generalization:** Robust cross-entropy convergence without overfitting on unseen headlines.

---

## 📁 Project Structure

```text
├── app.py                     # Streamlit web application with interactive UI
├── proj.ipynb                 # Jupyter Notebook for data prep, training & evaluation
├── ag_news_model.keras        # Serialized trained Bidirectional LSTM model
├── tokenizer.pkl              # Saved Keras Tokenizer vocabulary
├── requirements.txt           # Project dependencies and libraries
└── README.md                  # Detailed project documentation
```

## 💻 Web Application Demo
The web app allows users to:

Paste any custom news text or choose from predefined instant samples.

View the predicted news category with exact confidence scores.

Explore the full probability distribution via an interactive Donut Chart.

## 👨‍💻 Author
Yaarob Alhamamreh - GitHub: @yaarob-alhamamreh0

Focus: Artificial Intelligence & Deep Learning Engineering
