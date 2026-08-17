import streamlit as st
import numpy as np
import pickle
import time
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(page_title="Deep News Classifier", page_icon="🧠", layout="wide")

# Custom CSS for styling
st.markdown("""
<style>
    .main-title {
        font-size: 40px;
        font-weight: 800;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 18px;
        color: #6B7280;
        text-align: center;
        margin-bottom: 25px;
    }
    .hero-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        color: white;
        padding: 30px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)

# Load model and tokenizer
@st.cache_resource
def load_ai_assets():
    model = load_model("ag_news_model.keras")
    with open('tokenizer.pkl', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

model, tokenizer = load_ai_assets()
max_length = 120

classes_info = {
    0: "World 🌍",
    1: "Sports ⚽",
    2: "Business 💼",
    3: "Sci/Tech 🚀"
}

# Sidebar
with st.sidebar:
    st.markdown("# 🧠 AI Overview")
    st.info("Automated classification powered by **Bidirectional LSTM** & Word Embeddings.")
    st.markdown("---")
    st.markdown("### 👨‍💻 Project Team:")
    st.success("**Yaarob Al-Hamamreh**")
    st.markdown("---")
    st.markdown("### ⚙️ Stack:")
    st.code("TensorFlow / Keras\nPython / Pandas\nStreamlit UI")

# Main layout
st.markdown('<div class="main-title">Automated News Classification</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Powered by Deep Learning & Natural Language Processing</div>', unsafe_allow_html=True)

st.markdown("""
<div class="hero-box">
    <h2>Real-Time Intelligent Content Routing</h2>
    <p>Paste any global news headline or article excerpt below to classify it instantly.</p>
</div>
""", unsafe_allow_html=True)

user_input = st.text_area("News Text Input:", height=140, placeholder="Example: Apple unveils its next generation AI processors and devices...")

if st.button("🚀 Analyze & Classify", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Please enter text first.")
    else:
        with st.spinner("Analyzing text representations..."):
            seq = tokenizer.texts_to_sequences([user_input])
            padded = pad_sequences(seq, maxlen=max_length, padding='post', truncating='post')
            pred_probs = model.predict(padded, verbose=0)[0]
            
            class_idx = np.argmax(pred_probs)
            confidence = pred_probs[class_idx] * 100
            predicted_class = classes_info[class_idx]

        st.markdown("---")
        st.markdown("### 🎯 Classification Output")
        
        col1, col2 = st.columns(2)
        with col1:
            st.success(f"**Predicted Category:** \n# {predicted_class}")
        with col2:
            st.info(f"**Confidence:** \n# {confidence:.2f}%")
            
        st.markdown("---")
        st.markdown("#### 📊 Class Probability Distribution")
        
        prob_df = pd.DataFrame({
            "Category": [classes_info[i] for i in range(4)],
            "Probability (%)": [pred_probs[i] * 100 for i in range(4)]
        })
        
        st.bar_chart(prob_df.set_index("Category"))
        st.balloons()