import streamlit as st
import tensorflow as tf
import numpy as np
import pickle

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Foodie | AI Caption Studio",
    page_icon="🍓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- AESTHETIC CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

* {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at top left, #ffe3ec 0%, transparent 38%),
        radial-gradient(ellipse at top right, #e5e0ff 0%, transparent 35%),
        linear-gradient(135deg, #fff8f4, #fff5fb 50%, #f5f3ff);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}

.hero {
    background: linear-gradient(120deg, #ff8fab, #c8a2ff 55%, #8ec5fc);
    padding: 38px 30px;
    border-radius: 28px;
    color: white;
    text-align: center;
    box-shadow: 0 12px 35px rgba(188, 126, 190, 0.22);
    margin-bottom: 25px;
}

.hero h1 {
    font-size: clamp(30px, 4vw, 46px);
    font-weight: 800;
    margin: 0;
    color: white;
}

.hero p {
    font-size: 15px;
    margin-top: 12px;
    color: #fffaff;
}

.section-title {
    color: #59436b;
    font-weight: 700;
    font-size: 23px;
    margin: 12px 0 6px;
}

.subtitle {
    color: #8d7c98;
    font-size: 14px;
    margin-bottom: 20px;
}

div[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.78);
    border: 2px dashed #d8b4e2;
    border-radius: 22px;
    padding: 22px;
}

div[data-testid="stFileUploader"] section {
    border: none;
}

div[data-testid="stFileUploader"] label {
    color: #76528b;
    font-weight: 600;
}

div[data-testid="stImage"] img {
    border-radius: 22px;
    box-shadow: 0 8px 25px rgba(80, 50, 90, 0.12);
}

.stButton > button {
    background: linear-gradient(100deg, #ff8fab, #b69cff);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 13px 24px;
    font-weight: 700;
    font-size: 15px;
    width: 100%;
    transition: all 0.25s ease;
    box-shadow: 0 7px 18px rgba(193, 132, 195, 0.22);
}

.stButton > button:hover {
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(193, 132, 195, 0.35);
}

.caption-card {
    background: rgba(255,255,255,0.86);
    border: 1px solid #f2d7ee;
    border-radius: 23px;
    padding: 25px;
    margin-top: 20px;
    box-shadow: 0 8px 26px rgba(150, 105, 170, 0.10);
}

.caption-label {
    color: #b46e9b;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.caption-text {
    color: #59436b;
    font-size: 20px;
    font-weight: 600;
    line-height: 1.8;
    margin-top: 10px;
}

.feature-card {
    background: rgba(255,255,255,0.78);
    border: 1px solid #f0e0f4;
    border-radius: 20px;
    padding: 20px 12px;
    text-align: center;
    height: 100%;
}

.feature-icon {
    font-size: 29px;
}

.feature-name {
    color: #664b77;
    font-size: 14px;
    font-weight: 700;
    margin-top: 8px;
}

.feature-desc {
    color: #96859f;
    font-size: 11px;
    margin-top: 5px;
}

div[data-testid="stAlert"] {
    border-radius: 15px;
}

hr {
    border-color: #f0ddec;
    margin-top: 30px;
    margin-bottom: 25px;
}

.footer {
    text-align: center;
    color: #a08ba8;
    font-size: 12px;
    padding: 20px 0 5px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HERO ----------------
st.markdown("""
<div class="hero">
    <div style="font-size:42px;">🍓 🥐 🍰</div>
    <h1>Foodie</h1>
    <p>AI Food Image Caption Studio</p>
    <p>Turn your delicious food photos into beautiful words ✨</p>
</div>
""", unsafe_allow_html=True)

# ---------------- FEATURES ----------------
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📸</div>
        <div class="feature-name">Upload Photo</div>
        <div class="feature-desc">Choose your favourite food image</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🧠</div>
        <div class="feature-name">AI Powered</div>
        <div class="feature-desc">CNN + LSTM caption generation</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">💖</div>
        <div class="feature-name">Instant Caption</div>
        <div class="feature-desc">Generate a caption in seconds</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="section-title">✨ Create your food caption</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload a food photo and let AI describe what it sees.</div>',
    unsafe_allow_html=True
)

# ---------------- LOAD MODELS ----------------
@st.cache_resource
def load_models():
    caption_model = tf.keras.models.load_model(
        "best_food_caption_model.keras",
        compile=False
    )

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    cnn_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3)
    )

    return caption_model, tokenizer, cnn_model


try:
    model, tokenizer, cnn_model = load_models()
except Exception as error:
    st.error(f"Could not load the AI model: {error}")
    st.info(
        "Check that app.py, best_food_caption_model.keras, "
        "and tokenizer.pkl are in the same folder."
    )
    st.stop()


# ---------------- CAPTION GENERATION ----------------
def generate_caption(image):
    image = image.convert("RGB").resize((224, 224))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    features = cnn_model.predict(image_array, verbose=0)

    in_text = "start"
    max_length = 29

    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = tf.keras.utils.pad_sequences(
            [sequence],
            maxlen=29,
            padding="post"
        )

        prediction = model.predict(
            [features, sequence],
            verbose=0
        )

        word_index = int(np.argmax(prediction[0]))
        word = tokenizer.index_word.get(word_index)

        if word is None or word.lower() in ("end", "<end>"):
            break

        in_text += " " + word

    caption = in_text.replace("start", "").strip()
    return caption
# ---------------- UPLOAD AREA ----------------
uploaded_file = st.file_uploader(
    "📂 Choose a food image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG or PNG food photo."
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.markdown("#### 🖼️ Your selected image")
    st.image(image, caption="Your food inspiration ✨", use_container_width=True)

    if st.button("✨ Generate My Caption", type="primary"):
        with st.spinner("🍳 Our AI chef is preparing your caption..."):
            try:
                caption = generate_caption(image)

                st.markdown(f"""
                <div class="caption-card">
                    <div class="caption-label">💗 AI Generated Caption</div>
                    <div class="caption-text">{caption if caption else "No caption was generated."}</div>
                </div>
                """, unsafe_allow_html=True)

                if caption:
                    st.balloons()

            except Exception as error:
                st.error(f"Caption generation failed: {error}")

else:
    st.markdown("""
    <div class="caption-card" style="text-align:center;">
        <div style="font-size:40px;">🍜 🥗 🍕</div>
        <div style="color:#76528b;font-weight:700;font-size:18px;">
            Your next food story starts here!
        </div>
        <div style="color:#96859f;font-size:13px;margin-top:8px;">
            Upload an image above to get started.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown("<hr>", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    Made with 💗 and AI · Foodie Caption Studio<br>
    <span style="font-size:10px;">CNN + LSTM • Image Caption Generation</span>
</div>
""", unsafe_allow_html=True)