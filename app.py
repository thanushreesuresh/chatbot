import streamlit as st
import nltk
import ssl
import string
import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# FIX NLTK
# -------------------------

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download("punkt")
nltk.download("stopwords")

from nltk.corpus import stopwords
stop_words = set(stopwords.words("english"))

# -------------------------
# PREPROCESS
# -------------------------

def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [
        word for word in tokens
        if word not in stop_words and word not in string.punctuation
    ]
    return " ".join(tokens)

# -------------------------
# KNOWLEDGE BASE
# -------------------------

knowledge = {
    "python": "Python is a powerful programming language used in AI, ML, web development, and automation.",
    "machine learning": "Machine Learning allows systems to learn from data without being explicitly programmed.",
    "artificial intelligence": "Artificial Intelligence is the simulation of human intelligence in machines.",
    "data science": "Data Science extracts insights from data using statistics and machine learning.",
    "java": "Java is an object-oriented programming language widely used in enterprise applications.",
    "c programming": "C is a foundational programming language used in system and embedded programming.",
    "streamlit": "Streamlit is a Python library used to build interactive web apps easily.",
}

questions = list(knowledge.keys())

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform([preprocess(q) for q in questions])

# -------------------------
# RESPONSE FUNCTION
# -------------------------

def get_response(user_input):
    user_processed = preprocess(user_input)
    user_vec = vectorizer.transform([user_processed])

    similarity = cosine_similarity(user_vec, X)
    score = similarity.max()

    if score < 0.3:
        return "Hmm 🤔 I'm not confident about that. Try asking differently."

    index = similarity.argmax()
    return knowledge[questions[index]]

# -------------------------
# STREAMLIT UI
# -------------------------

st.set_page_config(page_title="AI Study Companion", page_icon="🎓")

# ---- DARK THEME + BLUE GLOW ----
st.markdown("""
<style>
body {
    background-color: #0e1117;
}

.chat-container {
    max-width: 800px;
    margin: auto;
}

.user-bubble {
    background-color: #1f2937;
    padding: 12px;
    border-radius: 12px;
    margin: 10px 0;
    text-align: right;
    color: white;
}

.bot-bubble {
    background-color: #111827;
    padding: 12px;
    border-radius: 12px;
    margin: 10px 0;
    text-align: left;
    color: #d1d5db;
    border-left: 3px solid #4da6ff;
}

.stTextInput>div>div>input {
    background-color: #1e1e2f;
    color: white;
    border-radius: 12px;
    border: 2px solid #4da6ff;
    padding: 12px;
    box-shadow: 0 0 10px #4da6ff;
}
</style>
""", unsafe_allow_html=True)

st.title("🎓 AI Study Companion")
st.write("Your Personal Offline Study Buddy 💙")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.text_input("Ask me something...")

if user_input:
    response = get_response(user_input)

    st.session_state.chat_history.append(("user", user_input))
    st.session_state.chat_history.append(("bot", response))

for role, message in st.session_state.chat_history:
    if role == "user":
        st.markdown(f'<div class="user-bubble">{message}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-bubble">{message}</div>', unsafe_allow_html=True)