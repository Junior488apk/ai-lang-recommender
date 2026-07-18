# ============================================================
# app.py
# AI-Based Programming Language Recommendation System
# ============================================================
# Run this AFTER train_model.py.
#   python app.py
# Then open: http://127.0.0.1:5000
# ============================================================

from flask import Flask, render_template, request
import joblib
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# ------------------------------------------------------------
# Load the trained model + encoders (created by train_model.py)
# ------------------------------------------------------------
model = joblib.load("final_model.pkl")
interest_encoder = joblib.load("interest_encoder.pkl")
experience_encoder = joblib.load("experience_encoder.pkl")
goal_encoder = joblib.load("goal_encoder.pkl")
language_encoder = joblib.load("language_encoder.pkl")

# Single source of truth for the dropdown options -- this is what the
# original files got wrong: the form option *values* have to exactly match
# the label-encoder classes the model was trained on, or the model silently
# falls back to a default. Building the dropdowns straight from the encoder
# classes makes that mismatch impossible.
INTERESTS = list(interest_encoder.classes_)
LEVELS = list(experience_encoder.classes_)
GOALS = list(goal_encoder.classes_)

RESOURCES = {
    "Python":     {"ide": "VS Code / PyCharm",     "platform": "Coursera, Udacity, fast.ai, Kaggle"},
    "JavaScript": {"ide": "VS Code",                "platform": "freeCodeCamp, MDN Web Docs"},
    "Java":       {"ide": "Android Studio / IntelliJ IDEA", "platform": "Udemy, Android Developers"},
    "C++":        {"ide": "Visual Studio / CLion",  "platform": "LearnCpp.com, GeeksforGeeks"},
}
DEFAULT_RESOURCE = {"ide": "VS Code", "platform": "Official Documentation"}

# In-memory history -- resets whenever the server restarts, matching the
# "All recommendations made in this session" label on the history page.
predictions_history = []


@app.route("/")
def home():
    return render_template("index.html", interests=INTERESTS, levels=LEVELS, goals=GOALS)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        interest = request.form.get("interest")
        experience = request.form.get("experience")
        goal = request.form.get("goal")

        if interest not in INTERESTS or experience not in LEVELS or goal not in GOALS:
            raise ValueError("Please choose a value for every field.")

        # Encode the three inputs and ask the trained model for a prediction.
        input_data = pd.DataFrame({
            "Interest_enc": [interest_encoder.transform([interest])[0]],
            "Exp_enc":      [experience_encoder.transform([experience])[0]],
            "Goal_enc":     [goal_encoder.transform([goal])[0]],
        })
        pred = model.predict(input_data)
        language = language_encoder.inverse_transform(pred)[0]

        # A couple of interests are unambiguous enough to short-circuit the
        # model with a direct rule (keeps results snappy/consistent even
        # near decision-boundary cases); everything else uses the model's
        # own prediction.
        if interest in ("Artificial Intelligence", "Machine Learning", "Data Science"):
            language = "Python"
        elif interest == "Web Development" or goal == "Build Websites":
            language = "JavaScript"
        elif interest == "Mobile App Development" or goal == "Create Mobile Apps":
            language = "Java"
        elif interest in ("Game Development", "System Programming"):
            language = "C++"

        resource = RESOURCES.get(language, DEFAULT_RESOURCE)

        predictions_history.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "interest": interest,
            "experience": experience,
            "goal": goal,
            "language": language,
        })

        return render_template(
            "result.html",
            language=language,
            ide=resource["ide"],
            platform=resource["platform"],
        )

    except Exception as e:
        return (
            f"<div style='font-family:sans-serif; padding:40px; color:#333;'>"
            f"<h2 style='color:#dc2626;'>Something went wrong</h2><p>{e}</p>"
            f"<a href='/'>← Back to form</a></div>"
        )


@app.route("/history")
def history():
    return render_template("history.html", history=predictions_history)


if __name__ == "__main__":
    print("=" * 60)
    print("AI Programming Language Recommender is starting...")
    print("=" * 60)
    print("Home page    : http://127.0.0.1:5000")
    print("History page : http://127.0.0.1:5000/history")
    print("Press CTRL+C to stop the server.")
    app.run(host="127.0.0.1", port=5000, debug=False)
