# ============================================================
# train_model.py
# AI-Based Programming Language Recommendation System
# ============================================================
# Run this file FIRST (and only once, or whenever you want to
# retrain). It builds the training dataset and saves the model
# + label encoders that app.py loads at runtime.
#
#   python train_model.py
# ============================================================

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

np.random.seed(42)

# ------------------------------------------------------------
# PART A: Build a synthetic-but-realistic training dataset
# ------------------------------------------------------------
INTERESTS = [
    "Artificial Intelligence", "Machine Learning", "Data Science",
    "Web Development", "Mobile App Development", "Game Development",
    "System Programming", "Cybersecurity",
]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
GOALS = [
    "Build Games", "Analyze Data", "Build Websites", "Train AI Models",
    "Create Mobile Apps", "Develop Secure Systems", "Learn Algorithms",
]

rows = []
for _ in range(6000):
    interest = np.random.choice(INTERESTS)
    level = np.random.choice(LEVELS)
    goal = np.random.choice(GOALS)

    if interest in ["Artificial Intelligence", "Machine Learning", "Data Science"]:
        lang = "Python"
    elif interest == "Web Development":
        lang = np.random.choice(["JavaScript", "Python"], p=[0.8, 0.2])
    elif interest == "Mobile App Development":
        lang = np.random.choice(["Java", "Python"], p=[0.7, 0.3])
    elif interest in ["Game Development", "System Programming"]:
        lang = np.random.choice(["C++", "Python"], p=[0.75, 0.25])
    else:  # Cybersecurity
        lang = "Python"

    rows.append([interest, level, goal, lang])

df = pd.DataFrame(rows, columns=["Interest", "Experience_Level", "Learning_Goal", "Recommended_Language"])
df.to_csv("programming_recommendation_dataset.csv", index=False)

print("Dataset created: programming_recommendation_dataset.csv")
print(f"  Shape: {df.shape}")
print("  Language distribution:")
print(df["Recommended_Language"].value_counts().to_string())

# ------------------------------------------------------------
# PART B: Encode + train
# ------------------------------------------------------------
interest_encoder = LabelEncoder()
experience_encoder = LabelEncoder()
goal_encoder = LabelEncoder()
language_encoder = LabelEncoder()

df["Interest_enc"] = interest_encoder.fit_transform(df["Interest"])
df["Exp_enc"] = experience_encoder.fit_transform(df["Experience_Level"])
df["Goal_enc"] = goal_encoder.fit_transform(df["Learning_Goal"])
df["Lang_enc"] = language_encoder.fit_transform(df["Recommended_Language"])

X = df[["Interest_enc", "Exp_enc", "Goal_enc"]]
y = df["Lang_enc"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
model.fit(X_train, y_train)

train_acc = model.score(X_train, y_train)
test_acc = model.score(X_test, y_test)

print("\n" + "=" * 60)
print("MODEL TRAINING COMPLETE")
print("=" * 60)
print(f"  Training accuracy: {train_acc:.2%}")
print(f"  Test accuracy:     {test_acc:.2%}")
print("=" * 60)
print("\nClassification report:")
print(classification_report(y_test, model.predict(X_test), target_names=language_encoder.classes_))

# ------------------------------------------------------------
# PART C: Save artifacts
# ------------------------------------------------------------
joblib.dump(model, "final_model.pkl")
joblib.dump(interest_encoder, "interest_encoder.pkl")
joblib.dump(experience_encoder, "experience_encoder.pkl")
joblib.dump(goal_encoder, "goal_encoder.pkl")
joblib.dump(language_encoder, "language_encoder.pkl")

print("\nSaved: final_model.pkl, interest_encoder.pkl, experience_encoder.pkl, "
      "goal_encoder.pkl, language_encoder.pkl")
print("\nNext step: run `python app.py` and open http://127.0.0.1:5000")
