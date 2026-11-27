"""
SMS Spam Detector — Streamlit web app
AIC354 Assignment 4 — Ammar
"""
import re
import string
import joblib
import streamlit as st

# ---------- Load the trained pipeline (cached) ----------
@st.cache_resource
def load_model():
    return joblib.load("spam_classifier.joblib")

MODEL = load_model()

# ---------- Same preprocessing as training ----------
def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()

# ---------- UI ----------
st.set_page_config(page_title="SMS Spam Detector", page_icon="✉️", layout="centered")

st.title("✉️ SMS Spam Detector")
st.caption("AIC354 Assignment 4 — Ammar  |  Multinomial NB + TF-IDF (unigrams + bigrams)")

st.markdown(
    "Paste an SMS message below and click **Classify** to see whether the model thinks "
    "it's spam or a legitimate message (ham)."
)

default_text = (
    "Congratulations! You've won a FREE iPhone. "
    "Click http://bit.ly/claim to redeem your prize now!"
)
msg = st.text_area("SMS message", value=default_text, height=120, max_chars=2000)

col1, col2 = st.columns([1, 3])
with col1:
    clicked = st.button("Classify", type="primary", use_container_width=True)

if clicked:
    if not msg.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned = clean(msg)
        pred = MODEL.predict([cleaned])[0]
        proba_spam = float(MODEL.predict_proba([cleaned])[0][1])

        st.markdown("### Result")
        if pred == 1:
            st.error(f"🚨 **SPAM** — model confidence **{proba_spam*100:.1f}%**")
        else:
            st.success(f"✅ **HAM** (not spam) — spam probability **{proba_spam*100:.1f}%**")

        st.progress(proba_spam, text=f"Spam probability: {proba_spam*100:.1f}%")

        with st.expander("Details"):
            st.write("**Cleaned text used by the model:**")
            st.code(cleaned or "(empty after cleaning)")
            st.write("**Raw prediction:**", "spam" if pred == 1 else "ham")

# ---------- Sidebar: examples + info ----------
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown(
        "- **Problem:** Binary text classification (spam vs. ham)\n"
        "- **Dataset:** UCI SMS Spam Collection (5,572 msgs)\n"
        "- **Features:** TF-IDF, 1–2-grams, sublinear TF\n"
        "- **Model:** Multinomial Naive Bayes (α = 0.1)\n"
        "- **Test accuracy:** 98.03%\n"
        "- **Test F1 (spam):** 0.922\n"
        "- **10-fold CV F1:** 0.936 ± 0.014"
    )
    st.header("📝 Try these")
    examples = [
        "Hey, are we still on for dinner tonight?",
        "URGENT! Your account has been suspended. Call 0800-123-456 immediately.",
        "Can you pick up some milk on your way home?",
        "WINNER!! Claim your £1000 prize by texting CLAIM to 87121 now.",
    ]
    for e in examples:
        if st.button(e, key=e, use_container_width=True):
            st.session_state["_demo"] = e
            st.rerun()

if "_demo" in st.session_state:
    st.info(f"Example loaded above — click **Classify**.  →  *{st.session_state.pop('_demo')}*")
