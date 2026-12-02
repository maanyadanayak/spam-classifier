import re
import joblib
import pandas as pd
import streamlit as st
from utils import clean_text

st.set_page_config(page_title="SMS Spam Detector", page_icon="🛡️", layout="centered")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container {max-width: 760px; padding-top: 2rem;}
    .hero {text-align: center; margin-bottom: 1.2rem;}
    .hero h1 {margin-bottom: 0.2rem;}
    .hero p {color: #6b7280; margin-top: 0;}
    .result-card {border-radius: 16px; padding: 1.4rem 1.6rem; margin-top: 1rem; text-align: center;}
    .spam {background: #fef2f2; border: 2px solid #ef4444; color: #991b1b;}
    .ham {background: #f0fdf4; border: 2px solid #22c55e; color: #166534;}
    .result-card h2 {margin: 0; font-size: 2rem;}
    .result-card p {margin: 0.3rem 0 0 0; font-size: 1.05rem;}
    .bar-bg {background: #e5e7eb; border-radius: 999px; height: 16px; overflow: hidden; margin-top: 0.6rem;}
    .bar-fill {height: 100%; border-radius: 999px;}
    .chip {display: inline-block; background: #fee2e2; color: #991b1b; border-radius: 999px;
           padding: 2px 12px; margin: 3px 4px 3px 0; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load("spam_model.joblib")


model = load_model()

SUSPICIOUS = [
    "free", "win", "winner", "won", "prize", "claim", "urgent", "cash", "call now",
    "txt", "reply", "congratulations", "offer", "guaranteed", "bonus", "click",
    "subscribe", "bid", "award", "selected", "limited", "stop",
]

EXAMPLES = {
    "🎁 Prize scam": "Congratulations! You've won a FREE £1000 prize. Call 09061701461 now to claim. T&Cs apply.",
    "⚡ Urgent offer": "URGENT! Your mobile number has been selected for a cash bonus. Txt WIN to 80086 to claim.",
    "💬 Normal chat": "Hey, are we still meeting for lunch tomorrow? Let me know what time works for you.",
    "📚 College msg": "Please submit your assignment before 5 PM today. The portal will close after that.",
}

# ---------- State ----------
if "msg" not in st.session_state:
    st.session_state.msg = ""
if "history" not in st.session_state:
    st.session_state.history = []


def set_example(text):
    st.session_state.msg = text


# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider(
        "Spam sensitivity",
        0.10, 0.90, 0.50, 0.05,
        help="Lower = flags more messages as spam. Higher = only flags very obvious spam.",
    )
    if st.button("🗑️ Clear history"):
        st.session_state.history = []
    st.divider()
    st.caption(
        "**How it works**\n\n"
        "Text is cleaned, converted to TF-IDF features, and classified by a "
        "machine learning model trained on the UCI SMS Spam Collection."
    )

# ---------- Header ----------
st.markdown(
    '<div class="hero"><h1>🛡️ SMS Spam Detector</h1>'
    "<p>Paste a message and find out if it's spam or safe.</p></div>",
    unsafe_allow_html=True,
)

# ---------- Examples ----------
st.caption("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(text,), use_container_width=True)

# ---------- Input ----------
st.text_area(
    "Message",
    key="msg",
    height=140,
    placeholder="Type or paste an SMS here...",
    label_visibility="collapsed",
)

check = st.button("🔍 Check message", type="primary", use_container_width=True)

# ---------- Prediction ----------
if check:
    message = st.session_state.msg
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(message)
        spam_prob = float(model.predict_proba([cleaned])[0][1])
        is_spam = spam_prob >= threshold

        if is_spam:
            st.markdown(
                f'<div class="result-card spam"><h2>🚨 SPAM</h2>'
                f"<p>Spam probability: <b>{spam_prob:.1%}</b></p></div>",
                unsafe_allow_html=True,
            )
            color = "#ef4444"
        else:
            st.markdown(
                f'<div class="result-card ham"><h2>✅ NOT SPAM</h2>'
                f"<p>Spam probability: <b>{spam_prob:.1%}</b></p></div>",
                unsafe_allow_html=True,
            )
            color = "#22c55e"

        st.markdown(
            f'<div class="bar-bg"><div class="bar-fill" '
            f'style="width:{spam_prob*100:.1f}%; background:{color};"></div></div>',
            unsafe_allow_html=True,
        )

        # Highlight suspicious words found in the message
        lowered = message.lower()
        found = [w for w in SUSPICIOUS if re.search(rf"\b{re.escape(w)}\b", lowered)]
        has_url = bool(re.search(r"http\S+|www\.\S+", lowered))
        has_long_num = bool(re.search(r"\d{5,}", message))

        if found or has_url or has_long_num:
            st.markdown("**Suspicious signals found:**")
            chips = "".join(f'<span class="chip">{w}</span>' for w in found)
            if has_url:
                chips += '<span class="chip">link</span>'
            if has_long_num:
                chips += '<span class="chip">long number</span>'
            st.markdown(chips, unsafe_allow_html=True)

        st.session_state.history.insert(
            0,
            {
                "Message": message[:70] + ("..." if len(message) > 70 else ""),
                "Result": "SPAM" if is_spam else "NOT SPAM",
                "Spam prob.": f"{spam_prob:.1%}",
            },
        )

# ---------- History ----------
if st.session_state.history:
    with st.expander("🕘 Recent checks", expanded=False):
        st.dataframe(
            pd.DataFrame(st.session_state.history[:10]),
            use_container_width=True,
            hide_index=True,
        )

st.caption("Built with scikit-learn and Streamlit · Minor project")