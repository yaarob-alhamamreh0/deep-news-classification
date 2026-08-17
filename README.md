# 🌐 AI-Powered News Topic Classification using Bidirectional LSTM

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

An end-to-end Deep Learning and Natural Language Processing (NLP) system designed to automatically classify unstructured news headlines and articles into four predefined categories: **World**, **Sports**, **Business**, and **Sci/Tech**. The project features a trained **Bidirectional LSTM** architecture and an interactive, real-time web application built with **Streamlit** and **Plotly**.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Model Architecture & Pipeline](#-model-architecture--pipeline)
- [Dataset Details](#-dataset-details)
- [Performance & Results](#-performance--results)
- [Project Structure](#-project-structure)
- [Getting Started & Installation](#-getting-started--installation)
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
