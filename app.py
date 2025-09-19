# app.py
import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(page_title="📨 Spam Detection", page_icon="✉️", layout="centered")

# ---- Load model components ----
@st.cache_resource
def load_models():
    base = Path(__file__).parent / "model"
 # folder where your files are
    vectorizer = joblib.load(base / "vetcortize.pkl")   # ✅ load correct vectorizer
    model = joblib.load(base / "best_model.pkl")        # ✅ load model
    try:
        label_encoder = joblib.load(base / "label_encoder.pkl")
    except Exception:
        label_encoder = None
    return vectorizer, model, label_encoder

vectorizer, model, label_encoder = load_models()

# ---- Helper prediction function ----
def predict(text: str):
    """
    text: Single string to classify
    returns: label string
    """
    X = vectorizer.transform([text])
    pred = model.predict(X)

    if label_encoder:
        label = label_encoder.inverse_transform(pred)[0]
    else:
        label = "spam" if int(pred[0]) == 1 else "not spam"

    return label


# ---- UI ----
st.title("📨 Spam Detection Webpage")
st.markdown("Enter an **Email, SMS, or Text** below to check if it’s spam.")

with st.form("input_form"):
    user_text = st.text_area(
        "✏️ Paste your message here:",
        height=200,
        placeholder="Type email, SMS, or text..."
    )
    submitted = st.form_submit_button("🔍 Predict")

if submitted:
    if not user_text.strip():
        st.warning("Please enter some text to classify.")
    else:
        label = predict(user_text)

        if str(label).lower() in ("spam", "1"):
            st.error("🚫 This looks like **SPAM**")
        else:
            st.success("✅ This looks **NOT SPAM**")


# ---- Footer ----
st.write("---")
st.caption("Powered by Streamlit + Scikit-learn")
