from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# ======================
# LOAD AND TRAIN MODEL
# ======================
data = pd.read_csv("spam_dataset.csv")

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data["message"])
y = data["label"]

model = MultinomialNB()
model.fit(X, y)

# ======================
# ROUTES
# ======================
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/check", methods=["POST"])
def check_message():
    msg = request.json["message"]
    vec = vectorizer.transform([msg])
    result = model.predict(vec)[0]

    if result == "spam":
        return jsonify({"status": "BLOCKED", "reason": "Spam Message"})
    elif result == "abusive":
        return jsonify({"status": "BLOCKED", "reason": "Abusive Message"})
    else:
        return jsonify({"status": "ALLOWED", "reason": "Safe Message"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

