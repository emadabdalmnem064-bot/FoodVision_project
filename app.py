"""Run with: streamlit run app.py"""
import streamlit as st
from PIL import Image, ImageOps

from predictor import FoodPredictor

st.set_page_config(page_title="FoodVision AI", page_icon="🍔")
st.title("🍔 FoodVision AI")
st.caption("Upload a food photo to identify it (101 food types).")


@st.cache_resource(show_spinner="Loading models...")
def load():
    return FoodPredictor()


def pretty(label):
    return label.replace("_", " ").title()


with st.sidebar:
    st.header("Settings")
    food_threshold = st.slider("Food filter threshold", 0.0, 1.0, 0.5, 0.05)
    conf_threshold = st.slider("Minimum confidence", 0.0, 1.0, 0.4, 0.05)

try:
    predictor = load()
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Put the training outputs next to app.py.")
    st.stop()

upload = st.file_uploader("Food image", type=["jpg", "jpeg", "png", "webp"])
if upload is None:
    st.stop()

try:
    image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
except OSError:
    st.error("Could not read this file as an image.")
    st.stop()
st.image(image, width=350)

if predictor.food_score(image) < food_threshold:
    st.warning("This doesn't look like food. Please upload a food photo.")
    st.stop()

results = predictor.top3(image)
label, confidence = results[0]

if confidence < conf_threshold:
    st.warning("Not sure about this one. Closest guesses are below.")
else:
    st.subheader(pretty(label))
    st.metric("Confidence", f"{confidence:.0%}")

st.write("**Top 3 predictions**")
for name, score in results:
    st.progress(score, text=f"{pretty(name)} ({score:.1%})")

if confidence < conf_threshold:
    st.stop()

facts = predictor.facts(label)
st.write("**Nutrition per 100 g (approximate)**")
if facts:
    cols = st.columns(4)
    for col, (title, key) in zip(cols, [("Calories", "calories"), ("Protein (g)", "protein_g"),
                                        ("Carbs (g)", "carbs_g"), ("Fat (g)", "fat_g")]):
        col.metric(title, f"{facts[key]:.0f}")
    st.caption(f"Source: USDA FoodData Central, matched as: {facts['usda_match']}")
else:
    st.info("No nutrition data for this food yet.")

if label in predictor.similar:
    st.write("**Similar foods:** " + ", ".join(map(pretty, predictor.similar[label])))

if st.checkbox("Show Grad-CAM (where the model looked)"):
    st.image(predictor.gradcam(image, label), width=350)
