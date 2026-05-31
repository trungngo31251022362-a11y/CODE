import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

MODEL_PATH = "face_model.h5"
NAMES_PATH = "face_names.txt"
IMG_SIZE = (200, 200)

if os.path.exists(NAMES_PATH):
    CLASS_NAMES = [x.strip() for x in open(NAMES_PATH, encoding="utf-8").readlines() if x.strip()]
else:
    CLASS_NAMES = [f"Người số {i}" for i in range(20)]

@st.cache_resource
def load_face_model():
    if not os.path.exists(MODEL_PATH):
        st.error("❌ Không tìm thấy file model. Hãy chắc chắn face_model.h5 nằm cùng thư mục!")
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH)

model = load_face_model()

def predict_face(image):
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image) / 255.0
    arr = np.expand_dims(arr, axis=0)
    
    pred = model.predict(arr)[0]
    idx = int(np.argmax(pred))
    confidence = float(pred[idx] * 100)
    
    if confidence < 40:
        return "Người Lạ (Unknown)", confidence
    return CLASS_NAMES[idx], confidence

st.set_page_config(page_title="Hệ thống Nhận diện Khuôn mặt", page_icon="👤", layout="centered")

st.markdown("""
<style>
.main-title { text-align: center; color: #1e3a8a; font-weight: 900; font-size: 40px; margin-bottom: 10px;}
.result-card { background: linear-gradient(135deg, #10b981, #059669); padding: 20px; border-radius: 15px; text-align: center; color: white; margin-top: 20px;}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-title'>FaceID Scanner 👤</div>", unsafe_allow_html=True)
st.write("<p style='text-align: center; color: #6b7280;'>Nhận diện 20 khuôn mặt đã được huấn luyện</p>", unsafe_allow_html=True)

option = st.radio("Chọn phương thức đầu vào:", ("Tải ảnh từ máy", "Chụp từ Webcam"), horizontal=True)

image = None
if option == "Tải ảnh từ máy":
    file = st.file_uploader("Chọn ảnh cần nhận diện...", type=["jpg", "jpeg", "png"])
    if file:
        image = Image.open(file)
else:
    cam_file = st.camera_input("Chụp một bức ảnh của bạn")
    if cam_file:
        image = Image.open(cam_file)

if image:
    st.image(image, caption="Ảnh đầu vào", use_container_width=True)
    
    if st.button("Quét Khuôn Mặt 🔍", use_container_width=True):
        with st.spinner("Hệ thống đang trích xuất đặc trưng khuôn mặt..."):
            name, conf = predict_face(image)
            
            st.markdown(f"""
            <div class="result-card">
                <h2 style='margin: 0;'>{name}</h2>
                <p style='font-size: 18px; margin: 5px 0 0 0;'>Độ khớp: <b>{conf:.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
