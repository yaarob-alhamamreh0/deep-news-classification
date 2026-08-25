import streamlit as st
import numpy as np
import pickle
import time
import pandas as pd
import plotly.express as px
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- 1. إعدادات الصفحة الأساسية ---
st.set_page_config(page_title="Deep News AI", page_icon="🌐", layout="wide", initial_sidebar_state="expanded")

# --- 2. تصميم CSS متقدم (Neon & Glassmorphism) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    .hero-box {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 40px;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        margin-bottom: 30px;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .hero-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: -webkit-linear-gradient(#00c6ff, #0072ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
    }
    .hero-subtitle {
        font-size: 1.2rem;
        color: #e2e8f0;
        font-weight: 300;
    }
    .stTextArea textarea {
        background-color: #111827;
        color: #f8fafc;
        border: 2px solid #3b82f6;
        border-radius: 12px;
        font-size: 16px;
    }
    .stTextArea textarea:focus {
        box-shadow: 0 0 15px rgba(59, 130, 246, 0.5);
        border-color: #60a5fa;
    }
    .result-card {
        background: rgba(17, 24, 39, 0.7);
        backdrop-filter: blur(10px);
        padding: 20px;
        border-radius: 15px;
        border: 1px solid rgba(255,255,255,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# --- 3. تحميل النموذج وتخزينه في الذاكرة ---
@st.cache_resource
def load_ai_assets():
    model = load_model("ag_news_model.keras")
    with open('tokenizer.pkl', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

model, tokenizer = load_ai_assets()
max_length = 120

# --- 4. قاعدة بيانات الفئات (مع صور عالية الجودة وألوان) ---
CATEGORY_DATA = {
    0: {"name": "World 🌍", "color": "#3b82f6", "img": "https://images.unsplash.com/photo-1521295121783-8a321d551ad2?q=80&w=1000&auto=format&fit=crop"},
    1: {"name": "Sports ⚽", "color": "#10b981", "img": "https://images.unsplash.com/photo-1461896836934-ffe607ba8211?q=80&w=1000&auto=format&fit=crop"},
    2: {"name": "Business 💼", "color": "#f59e0b", "img": "https://images.unsplash.com/photo-1611974789855-9c2a0a7236a3?q=80&w=1000&auto=format&fit=crop"},
    3: {"name": "Sci/Tech 🚀", "color": "#8b5cf6", "img": "https://images.unsplash.com/photo-1451187580459-43490279c0fa?q=80&w=1000&auto=format&fit=crop"}
}

# --- 5. القائمة الجانبية (Sidebar) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/9632/9632296.png", width=100)
    st.markdown("## 🧠 Neural Engine")
    st.caption("Bidirectional LSTM Pipeline")
    st.markdown("---")
    st.markdown("### 👨‍💻 Developed By:")
    st.success("**Yaarob Al-Hamamreh**")
    st.success("**Zaid Al-Hamamreh**")
    st.success("**Sohaeb Mehdawi**")
    st.markdown("---")
    st.markdown("### ⚙️ Technologies:")
    st.code("• TensorFlow 2.x\n• Keras (Bi-LSTM)\n• Plotly & Streamlit")

# --- 6. واجهة المستخدم الرئيسية ---
st.markdown("""
<div class="hero-box">
    <div class="hero-title">AI News Classifier</div>
    <div class="hero-subtitle">Experience real-time contextual text classification powered by Deep Learning.</div>
</div>
""", unsafe_allow_html=True)

# نظام إدخال الأمثلة السريعة (تتغير تلقائياً في مربع النص)
st.markdown("#### ✨ Try a quick example:")
col_ex1, col_ex2, col_ex3 = st.columns(3)

def set_text(text):
    st.session_state.news_input = text

with col_ex1:
    st.button("⚽ Sports Example", on_click=set_text, args=("Real Madrid wins the Champions League after a dramatic comeback in the final minutes.",), use_container_width=True)
with col_ex2:
    st.button("💼 Business Example", on_click=set_text, args=("Global oil prices drop as inflation fears ease and tech stocks rally in Wall Street.",), use_container_width=True)
with col_ex3:
    st.button("🚀 Tech Example", on_click=set_text, args=("OpenAI announces a new artificial intelligence model that can reason and solve complex math.",), use_container_width=True)

# مربع النص المرتبط بالحالة (Session State)
user_input = st.text_area("Or type your own news here:", height=120, key="news_input", placeholder="Paste any news article or headline...")

# --- 7. التحليل واستخراج النتائج ---
if st.button("🔮 Analyze Content", type="primary", use_container_width=True):
    if user_input.strip() == "":
        st.warning("⚠️ Please provide some text to analyze.")
    else:
        # مؤثرات تحميل بصرية
        with st.spinner("Initializing Deep Neural Networks..."):
            time.sleep(0.5)
            
            # المعالجة
            seq = tokenizer.texts_to_sequences([user_input])
            padded = pad_sequences(seq, maxlen=max_length, padding='post', truncating='post')
            pred_probs = model.predict(padded, verbose=0)[0]
            
            class_idx = np.argmax(pred_probs)
            confidence = pred_probs[class_idx] * 100
            
            cat_data = CATEGORY_DATA[class_idx]

        st.toast("Analysis Complete!", icon="✅")
        st.markdown("---")
        st.markdown("### 📊 AI Classification Report")
        
        # تقسيم الشاشة لقسمين (يسار للصورة والنتيجة، يمين للرسم البياني)
        res_col1, res_col2 = st.columns([1.2, 2])
        
        with res_col1:
            st.markdown(f"""
            <div class="result-card">
                <h3 style='color: {cat_data["color"]}; margin-bottom: 0;'>{cat_data["name"]}</h3>
                <p style='font-size: 1.2rem; color: #a1a1aa;'>Confidence: <b>{confidence:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
            st.write("")
            # عرض صورة تعبر عن التصنيف
            st.image(cat_data["img"], caption=f"AI Theme: {cat_data['name'].split()[0]}", use_container_width=True)
            
        with res_col2:
            # رسم بياني احترافي جداً باستخدام Plotly (Donut Chart)
            df_probs = pd.DataFrame({
                "Category": [CATEGORY_DATA[i]["name"] for i in range(4)],
                "Probability": [pred_probs[i] * 100 for i in range(4)]
            })
            
            fig = px.pie(df_probs, values='Probability', names='Category', hole=0.6,
                         color='Category',
                         color_discrete_map={
                             CATEGORY_DATA[0]["name"]: CATEGORY_DATA[0]["color"],
                             CATEGORY_DATA[1]["name"]: CATEGORY_DATA[1]["color"],
                             CATEGORY_DATA[2]["name"]: CATEGORY_DATA[2]["color"],
                             CATEGORY_DATA[3]["name"]: CATEGORY_DATA[3]["color"]
                         })
            
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white", family="Poppins"),
                margin=dict(t=20, b=20, l=20, r=20),
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            fig.update_traces(textposition='outside', textinfo='percent+label', 
                              hoverinfo='label+percent', marker=dict(line=dict(color='#111827', width=2)))
            
            st.plotly_chart(fig, use_container_width=True)
            
        # مؤثر الاحتفال إذا كانت الثقة عالية
        if confidence > 85:
            st.balloons()