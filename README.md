# AI-Based Programming Language Recommendation System

A small Flask app that recommends a programming language (plus IDE and
learning platforms) based on your interest, experience level, and goal,
using a RandomForest model trained on a synthetic dataset.

## Files

```
ai_lang_recommender/
├── train_model.py      # builds the dataset + trains/saves the model
├── app.py               # Flask server (routes: /, /predict, /history)
├── requirements.txt
└── templates/
    ├── index.html        # the input form
    ├── result.html        # the recommendation
    └── history.html      # session history table
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python train_model.py   # step 1 -- creates final_model.pkl + *_encoder.pkl
python app.py            # step 2 -- starts the server
```

Then open **http://127.0.0.1:5000**.

- `/` — pick your interest, experience level, and goal
- `/predict` — POST target that returns the recommendation page
- `/history` — table of every recommendation made this session (resets when
  the server restarts, since history is kept in memory rather than a
  database)

## What changed vs. the original notebooks

You had six near-duplicate notebook exports of this project. Here's what I
found and what this version fixes:

- **`ABK__1_.html` / `arkerman.html`** — these two were essentially the same,
  and the most complete: a 3-step pipeline (train → build templates → Flask
  app) whose UI is the dark glassmorphism design in your screenshots,
  including the `/history` page. This became the base for the version above.
- **`RAUDA__1_.html` / `Project_1.html`** — same core pipeline but two real
  bugs: (1) the dropdown `value`s on the form (e.g. `"AI"`) didn't match the
  labels the model was actually trained on (e.g. `"Artificial Intelligence"`),
  so the trained model itself always saw an unrecognized value and silently
  fell back to a default — only the hardcoded if/elif rules after it were
  doing any real work; (2) there's no `/history` route or link at all, even
  though the UI you showed me includes a full history page.
- **`SALAM__1_.html` / `Project_2.html`** — a different, Bootstrap-based
  light-theme UI with different form choices entirely (e.g. "Get a Job",
  "Career Switch") that don't match your screenshots, and it reloads all
  four `.pkl` files from disk on every single prediction request instead of
  once at startup.

The version in this project:
- Fixes the value-mismatch bug for good by generating the dropdown options
  directly from the trained encoders (`interest_encoder.classes_`, etc.),
  so the form and the model can never drift out of sync again.
- Keeps the exact UI from your screenshots (dark gradient, glass card,
  history table).
- Loads the model once at startup rather than per-request.
- Ships as separate `templates/*.html` files instead of being generated
  at runtime from Python strings — easier to edit and preview directly.
