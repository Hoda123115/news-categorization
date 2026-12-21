import streamlit as st
from model.predict import inference

st.set_page_config(page_title="News Categorization", page_icon="📰")

st.title("News Categorization")
st.write("Paste a news article and the model will predict its category (World, Sports, Business, Sci/Tech).")

examples = {
    "Write my own": "",
    "Sports example": "Manchester United beat Chelsea 2-1 in a thrilling Premier League match.",
    "Business example": "Stocks fall as oil prices jump to a new record high.",
    "Sci/Tech example": "Apple unveils new chip for its next generation of laptops.",
    "World example": "UN leaders meet to discuss the ceasefire in the region.",
}

choice = st.selectbox("Choose an example or write your own", list(examples.keys()))
text = st.text_area("Article text", value=examples[choice], height=200)

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text first.")
    else:
        result = inference(text)
        st.success("Predicted category: " + result["label"])
        st.write("Confidence: " + str(round(result["confidence"] * 100, 1)) + "%")

        st.subheader("All categories")
        for name, score in sorted(result["scores"].items(), key=lambda x: x[1], reverse=True):
            st.write(name + ": " + str(round(score * 100, 1)) + "%")
            st.progress(score)