import streamlit as st
import joblib
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Load NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Load model and vectorizer
model = joblib.load("../models/logistic_regression.pkl")
tfidf = joblib.load("../models/tfidf_vectorizer.pkl")


# ----------------------------
# Text preprocessing
# ----------------------------
def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"@\w+", "", text)

    text = re.sub(r"#", "", text)

    text = re.sub(r"\d+", "", text)

    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = text.split()

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 2
    ]

    return " ".join(tokens)


# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(
    page_title="AI Sentiment Analysis",
    page_icon="😊",
    layout="centered"
)

st.title("😊 AI Sentiment Analysis")

st.write(
    "Analyze Twitter posts or product reviews using Machine Learning."
)

user_input = st.text_area(
    "Enter your text"
)

if st.button("Analyze Sentiment"):

    if user_input.strip() == "":

        st.warning("Please enter some text.")

    else:

        clean_text = preprocess_text(user_input)

        vector = tfidf.transform([clean_text])

        prediction = model.predict(vector)[0]

        probability = model.predict_proba(vector)[0]

        labels = {
            0: "Negative 😠",
            1: "Neutral 😐",
            2: "Positive 😊"
        }

        st.success(
            f"Prediction: {labels[prediction]}"
        )

        st.subheader("Confidence")

        st.bar_chart(probability)