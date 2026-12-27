import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import segmentation_models_pytorch as smp

import utils

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(DEMO_DIR, "checkpoints")
SAMPLES_DIR = os.path.join(DEMO_DIR, "samples")
# Weights of the final model (seed 42, half precision), used when there is no local checkpoint
WEIGHTS_PATH = os.path.join(DEMO_DIR, "weights", "unet_resnet50_suim.pth")
IMG_H, IMG_W = 256, 320   

st.set_page_config(page_title="SUIM Segmentation", layout="wide")


@st.cache_resource
def load_model():
    net = smp.Unet(encoder_name="resnet50", encoder_weights=None,
                   in_channels=utils.IN_CHANNELS, classes=utils.NUM_CLASSES)
    ckpts = [f for f in os.listdir(CKPT_DIR) if f.endswith(".ckpt")] if os.path.isdir(CKPT_DIR) else []
    if ckpts:
        model = utils.LitSegModel.load_from_checkpoint(os.path.join(CKPT_DIR, ckpts[0]),
                                                       model=net, map_location="cpu")
        return model.eval()
    net.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    return net.eval()


st.title("Semantic Segmentation of Underwater Imagery")
st.caption(
    "U-Net with an ImageNet-pretrained ResNet-50 encoder, fine-tuned on the SUIM dataset "
    "(Islam et al., *Semantic Segmentation of Underwater Imagery: Dataset and Benchmark*, IROS 2020). "
    f"Images are resized to {IMG_W}x{IMG_H} and normalised with ImageNet statistics. "
    "The predicted mask is then resized back to the original resolution."
)

model = load_model()

with st.sidebar:
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    samples = sorted(os.listdir(SAMPLES_DIR)) if os.path.isdir(SAMPLES_DIR) else []
    sample = st.selectbox("Or pick an example", ["—"] + samples)
    alpha = st.slider("Mask opacity", 0.0, 1.0, 0.3)

    st.subheader("Classes")
    for i, name in enumerate(utils.CLASS_NAMES):
        r, g, b = utils.index_to_rgb(np.array(i))
        st.markdown(
            f"<span style='background:rgb({r},{g},{b});padding:0 10px;"
            f"border:1px solid #888'>&nbsp;</span> {name}",
            unsafe_allow_html=True,
        )

# Read the image from the upload, or fall back to the selected example
if uploaded_file is not None:
    file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
elif sample != "—":
    image = cv2.imread(os.path.join(SAMPLES_DIR, sample), cv2.IMREAD_COLOR)
else:
    image = None

if image is not None:
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]

    # Inference
    x = utils.get_eval_transform(IMG_H, IMG_W)(image=image)["image"].unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    pred = probs.argmax(0).numpy().astype(np.uint8)
    conf = probs.max(0).values.numpy()

    # Back to the original resolution
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
    conf = cv2.resize(conf, (w, h), interpolation=cv2.INTER_LINEAR)

    mask = utils.index_to_rgb(pred)
    overlay = cv2.addWeighted(image, 1 - alpha, mask, alpha, 0)
    heatmap = cv2.applyColorMap((conf * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    col1, col2, col3 = st.columns(3)
    col1.image(image, caption="Image", width="stretch")
    col2.image(mask, caption="Prediction", width="stretch")
    col3.image(overlay, caption="Overlay", width="stretch")

    col4, col5 = st.columns([2, 1])
    col4.image(heatmap, caption=f"Confidence (mean {conf.mean():.2f})", width="stretch")

    share = np.bincount(pred.ravel(), minlength=utils.NUM_CLASSES) / pred.size
    col5.dataframe(
        pd.DataFrame({"Class": utils.CLASS_NAMES, "Predicted %": (share * 100).round(1)}),
        hide_index=True,
    )

    st.download_button(
        "Download predicted mask",
        data=cv2.imencode(".png", cv2.cvtColor(mask, cv2.COLOR_RGB2BGR))[1].tobytes(),
        file_name="prediction.png",
        mime="image/png",
    )
