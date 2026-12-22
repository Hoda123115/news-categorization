import streamlit as st

st.set_page_config(page_title="News Categorization", page_icon="📰", layout="centered")

CATEGORIES = {
    "World": {"icon": "🌍", "color": "#E2BF8A"},
    "Sports": {"icon": "⚽", "color": "#9CAF88"},
    "Business": {"icon": "💼", "color": "#D08A5C"},
    "Sci/Tech": {"icon": "🔬", "color": "#8FB3C4"},
}

EXAMPLES = {
    "Write my own": "",
    "Sports example": "Manchester United beat Chelsea 2-1 in a thrilling Premier League match.",
    "Business example": "Stocks fall as oil prices jump to a new record high.",
    "Sci/Tech example": "Apple unveils new chip for its next generation of laptops.",
    "World example": "UN leaders meet to discuss the ceasefire in the region.",
}

st.markdown(
    """
<style>
footer {visibility: hidden;}
.block-container { padding-top: 2rem; max-width: 780px; }
.hero {
    background: linear-gradient(135deg, #725848 0%, #A68B6E 100%);
    padding: 2.2rem 1.5rem; border-radius: 20px; text-align: center;
    margin-bottom: 1.6rem; box-shadow: 0 8px 40px rgba(226, 191, 138, 0.18);
    border: 1px solid rgba(245, 232, 206, 0.15);
}
.hero h1 { color: #F5E8CE; margin: 0; font-size: 2.3rem; font-weight: 800; }
.hero p { color: #F5E8CE; opacity: 0.9; margin: 0.5rem 0 0 0; font-size: 1.05rem; }
.chips { margin-top: 1rem; }
.chip {
    display: inline-block; background: rgba(21,16,12,0.45); color: #F5E8CE;
    padding: 0.28rem 0.85rem; border-radius: 999px; margin: 0.15rem; font-size: 0.9rem;
    border: 1px solid rgba(245,232,206,0.3);
}
.result-card { border-radius: 18px; padding: 1.5rem 1.6rem; margin: 1.4rem 0 1.2rem 0; }
.result-label { font-size: 0.8rem; opacity: 0.75; text-transform: uppercase; letter-spacing: 0.12em; }
.result-value { font-size: 2.4rem; font-weight: 800; margin: 0.3rem 0; }
.result-conf { font-size: 1.05rem; opacity: 0.9; }
.section-title { font-size: 1.2rem; font-weight: 700; margin: 1.2rem 0 0.4rem 0; color: #E2BF8A; }
.bar-row { display: flex; align-items: center; margin: 0.65rem 0; }
.bar-name { width: 140px; font-weight: 600; }
.bar-track { flex: 1; height: 14px; background: rgba(245,232,206,0.10); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }
.bar-pct { width: 75px; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
.footer { text-align: center; opacity: 0.5; font-size: 0.85rem; margin-top: 2.5rem; }
div.stButton > button {
    width: 100%; border-radius: 14px; padding: 0.75rem 0; font-weight: 700; font-size: 1.05rem;
    background: linear-gradient(135deg, #E2BF8A, #A68B6E); color: #15100C; border: none;
}
div.stButton > button:hover { filter: brightness(1.12); color: #15100C; }
textarea { border-radius: 12px !important; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_predictor():
    from model.predict import inference
    return inference


# ---------- Sidebar ----------
with st.sidebar:
    st.header("About")
    st.write("A news classifier built as the final project of the Route AI & ML course.")
    st.subheader("Model")
    st.write("Fine-tuned **DistilBERT**")
    st.table({"Model": ["TF-IDF + SVM", "DistilBERT"], "Test Accuracy": ["91.7%", "94.4%"]})
    st.subheader("Dataset")
    st.write("AG News: 120,000 training and 7,600 test articles, 4 balanced classes.")
    st.subheader("Links")
    st.markdown("[GitHub Repository](https://github.com/Hoda123115/news-categorization)")
    st.markdown("[Model on Hugging Face](https://huggingface.co/mahmoudyousery/news-distilbert-agnews)")

# ---------- Header ----------
chips = "".join(
    '<span class="chip">' + info["icon"] + " " + name + "</span>" for name, info in CATEGORIES.items()
)
st.markdown(
    '<div class="hero"><h1>📰 News Categorization</h1>'
    "<p>Paste a news article and let AI detect its topic.</p>"
    '<div class="chips">' + chips + "</div></div>",
    unsafe_allow_html=True,
)

# ---------- Input ----------
choice = st.selectbox("Choose an example or write your own", list(EXAMPLES.keys()))
text = st.text_area(
    "Article text",
    value=EXAMPLES[choice],
    height=180,
    placeholder="Paste a headline or a short news article here...",
)
st.caption("Characters: " + str(len(text)) + "  |  The model reads the first ~50 words of the article.")

# ---------- Prediction ----------
if st.button("🔍 Predict category"):
    if text.strip() == "":
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Loading model and analyzing the article..."):
            inference = load_predictor()
            result = inference(text)

        label = result["label"]
        info = CATEGORIES.get(label, {"icon": "📰", "color": "#A68B6E"})
        color = info["color"]
        confidence = result["confidence"] * 100

        st.markdown(
            '<div class="result-card" style="background: linear-gradient(135deg, '
            + color + "40, " + color + "10); border: 1px solid " + color
            + "; box-shadow: 0 0 35px " + color + '40;">'
            '<div class="result-label">Predicted category</div>'
            '<div class="result-value" style="color:' + color + ';">' + info["icon"] + " " + label + "</div>"
            '<div class="result-conf">Confidence: <b>' + format(confidence, ".1f") + "%</b></div>"
            "</div>",
            unsafe_allow_html=True,
        )

        if confidence < 60:
            st.info("Low confidence: this article may fit more than one category.")

        st.markdown('<div class="section-title">All categories</div>', unsafe_allow_html=True)
        for name, score in sorted(result["scores"].items(), key=lambda x: x[1], reverse=True):
            cat = CATEGORIES.get(name, {"icon": "📰", "color": "#A68B6E"})
            pct = score * 100
            st.markdown(
                '<div class="bar-row">'
                '<div class="bar-name">' + cat["icon"] + " " + name + "</div>"
                '<div class="bar-track"><div class="bar-fill" style="width:' + format(pct, ".1f")
                + "%; background:" + cat["color"] + "; box-shadow: 0 0 10px " + cat["color"] + '60;"></div></div>'
                '<div class="bar-pct">' + format(pct, ".1f") + "%</div>"
                "</div>",
                unsafe_allow_html=True,
            )

st.markdown(
    '<div class="footer">Route AI & ML Final Project | DistilBERT fine-tuned on AG News</div>',
    unsafe_allow_html=True,
)