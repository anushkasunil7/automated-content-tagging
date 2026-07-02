from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load AI model and vectorizer
model = joblib.load("tag_model.pk1")
vectorizer = joblib.load("vectorizer.pk1")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        text = request.form["text"]

        text_vector = vectorizer.transform([text])

        prediction = model.predict(text_vector)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)