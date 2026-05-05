from flask import Flask, request, render_template
import pickle
import numpy as np
import re
import string

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# ---------------- TEXT CLEANING ----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.strip()
    return text

# ---------------- STYLE FEATURES ----------------
def style_features(text):
    words = text.split()
    sentences = text.split(".")
    
    return [
        len(words),  # word count
        len(text),   # char count
        len(set(words)) / len(words) if words else 0,  # vocab richness
        np.std([len(s.split()) for s in sentences]) if len(sentences) > 1 else 0,
        text.count("!"),
        text.count("?")
    ]

# ---------------- AI FEATURES ----------------
def ai_features(text):
    words = text.split()
    
    return [
        len(set(words)) / len(words) if words else 0,  # repetition
        np.var([len(w) for w in words]) if words else 0  # word variance
    ]

# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        review = request.form["review"]
        rating = int(request.form["rating"])

        # Preprocess
        clean = clean_text(review)

        # Feature extraction (must match training)
        text_vec = tfidf.transform([clean]).toarray()
        style_vec = np.array([style_features(clean)]) * 10
        ai_vec = np.array([ai_features(clean)]) * 10
        rating_vec = np.array([[rating]]) * 5

        # Combine features
        final_input = np.hstack((text_vec, style_vec, ai_vec, rating_vec))

        # Prediction (returns "CG" or "OR")
        prediction = model.predict(final_input)[0]

        # ✅ FIXED LABEL LOGIC
        result = "Fake Review ❌" if prediction == "CG" else "Genuine Review ✅"

    return render_template("index.html", result=result)

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)