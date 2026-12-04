from pathlib import Path
import urllib.request
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="DenseNet121 Chest X-Ray Screening", layout="wide")

IMG_SIZE = (224, 224)
CLASS_NAMES = ["Normal", "Pneumonia", "TB"]
MODEL_PATH = Path("outputs/models/densenet121_cxr.keras")
MODEL_URL = "https://github.com/azubuikegoodness659-creator/chest-xray-densenet121-app/releases/download/v1.0-model/densenet121_cxr.keras"



@st.cache_resource
def load_cxr_model():
    if not MODEL_PATH.exists():
        if not MODEL_URL.startswith("http"):
            st.error("Set MODEL_URL in imageapp.py to your GitHub Release asset download URL.")
            st.stop()
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with st.spinner("Downloading DenseNet121 model weights on first startup..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH)


def find_densenet_backbone(model):
    for layer in model.layers:
        if "densenet" in layer.name.lower() and isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("Nested DenseNet backbone not found in model.")


def compute_gradcam(full_model, img_array, pred_index=None):
    backbone = find_densenet_backbone(full_model)
    last_conv = backbone.get_layer("relu")
    feat_extractor = tf.keras.Model(backbone.inputs, [last_conv.output, backbone.output])

    head_layers = []
    passed_backbone = False
    for layer in full_model.layers:
        if layer.name == backbone.name:
            passed_backbone = True
            continue
        if passed_backbone:
            head_layers.append(layer)

    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, feat_vec = feat_extractor(img_tensor, training=False)
        tape.watch(conv_outputs)
        x = feat_vec
        for h_layer in head_layers:
            x = h_layer(x, training=False)
        preds = x
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), preds[0].numpy(), pred_index


def check_image_sharpness(gray_img):
    return float(cv2.Laplacian(gray_img, cv2.CV_64F).var())


def reset_uploader():
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    st.rerun()


if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0

st.title("Chest X-Ray Disease Classification & Grad-CAM Screening")
st.caption("DenseNet121 Diagnostic Aid — Normal | Pneumonia | Tuberculosis (TB)")

model = load_cxr_model()

header_left, header_right = st.columns([3.5, 1.5])
with header_left:
    st.markdown("**Drag and drop** a chest X-ray image below, or click **Browse files**.")
with header_right:
    if st.button("Predict Another Image", key="top_reset_btn", type="primary", use_container_width=True):
        reset_uploader()

uploaded_file = st.file_uploader(
    "Drag and drop chest X-ray here (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    key=f"cxr_uploader_{st.session_state['uploader_key']}",
)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if bgr is None:
        st.error("Could not decode the uploaded image. Please upload a valid JPG or PNG X-ray.")
        st.stop()

    rgb_resized = cv2.cvtColor(cv2.resize(bgr, IMG_SIZE), cv2.COLOR_BGR2RGB)
    gray_resized = cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2GRAY)
    sharpness = check_image_sharpness(gray_resized)

    inp = tf.keras.applications.densenet.preprocess_input(rgb_resized.astype(np.float32)[None, ...])
    heatmap, probs, pred_idx = compute_gradcam(model, inp)

    heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.cvtColor(cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.60 * rgb_resized + 0.40 * heatmap_color)

    if sharpness < 60.0:
        st.warning(
            f"Low image sharpness detected (score: {sharpness:.1f}). Blurry or low-resolution phone captures "
            "can reduce diagnostic accuracy and cause false-positive TB predictions. Retake a sharper photo if possible."
        )

    col1, col2, col3 = st.columns([1, 1, 1.1])
    with col1:
        st.subheader("Uploaded X-Ray")
        st.image(rgb_resized, use_container_width=True)
    with col2:
        st.subheader("Grad-CAM Lung Focus")
        st.image(overlay, use_container_width=True)
    with col3:
        st.subheader("Prediction Results")
        st.metric("Predicted Condition", CLASS_NAMES[pred_idx], f"{probs[pred_idx]*100:.2f}% confidence")
        for idx, cls_name in enumerate(CLASS_NAMES):
            st.write(f"**{cls_name}**: {probs[idx]*100:.2f}%")
            st.progress(float(probs[idx]))

    st.divider()
    if st.button("Predict Another Image", key="bottom_reset_btn", type="primary"):
        reset_uploader()

st.caption("Disclaimer: Educational and assistive screening aid only; not a substitute for clinical diagnosis.")
