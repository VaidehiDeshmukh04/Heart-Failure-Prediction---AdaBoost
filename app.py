import math
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

# Only load pickle files you trust: loading one can run code
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "AdaBoost.pkl"  # file names are case-sensitive on Render
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# name: (label, [(text shown, number sent to model)])
# Codes assume LabelEncoder (alphabetical) order. Check your training notebook.
CHOICES = {
    "Gender": ("Gender", [("Female", 0), ("Male", 1)]),
    "ChestPainType": ("Chest pain type", [
        ("Asymptomatic (ASY)", 0), ("Atypical angina (ATA)", 1),
        ("Non-anginal pain (NAP)", 2), ("Typical angina (TA)", 3)]),
    "FastingBS": ("Fasting blood sugar above 120 mg/dl", [("No", 0), ("Yes", 1)]),
    "RestingECG": ("Resting ECG", [("LV hypertrophy", 0), ("Normal", 1), ("ST abnormality", 2)]),
    "ExerciseAngina": ("Exercise-induced angina", [("No", 0), ("Yes", 1)]),
    "ST_Slope": ("ST slope", [("Down", 0), ("Flat", 1), ("Up", 2)]),
}
# name: (label, min, max, step)
NUMBERS = {
    "Age": ("Age (years)", 1, 120, 1),
    "RestingBP": ("Resting blood pressure (mm Hg)", 50, 250, 1),
    "Cholesterol": ("Cholesterol (mg/dl)", 50, 700, 1),
    "MaxHR": ("Maximum heart rate", 50, 250, 1),
    "Oldpeak": ("Oldpeak (ST depression)", -5, 10, 0.1),
}
FEATURES = list(model.feature_names_in_)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart Disease Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; }
  body { font-family: system-ui, sans-serif; min-height: 100vh; padding: 32px 16px;
         background: linear-gradient(135deg, #9f1239, #312e81); color: #1f2937; }
  .card { max-width: 760px; margin: auto; background: #fff; border-radius: 20px;
          overflow: hidden; box-shadow: 0 20px 50px rgba(0,0,0,.3); }
  header { padding: 28px; background: #fff1f2; text-align: center; }
  header p { margin-top: 6px; color: #4b5563; }
  form { padding: 28px; display: grid; gap: 18px;
         grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
  label { display: block; font-size: 14px; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 12px; font-size: 16px; border: 1px solid #d1d5db;
                  border-radius: 10px; background: #fff; }
  input:focus, select:focus { outline: 3px solid #fecdd3; border-color: #be123c; }
  button { grid-column: 1 / -1; padding: 14px; font-size: 17px; font-weight: 700; border: 0;
           border-radius: 10px; background: #be123c; color: #fff; cursor: pointer; }
  button:hover { background: #9f1239; }
  .box { margin: 0 28px 28px; padding: 20px; border-radius: 12px; text-align: center; }
  .high, .error { background: #fef2f2; color: #991b1b; }
  .low { background: #f0fdf4; color: #166534; }
  footer { padding: 0 28px 24px; font-size: 13px; color: #6b7280; text-align: center; }
</style>
</head>
<body>
<main class="card">
  <header>
    <h1>&#10084;&#65039; Heart Disease Predictor</h1>
    <p>Fill in the patient details and click Predict.</p>
  </header>
  <form method="post">
    {% for name in features %}
    <div>
      {% if name in choices %}
      <label for="{{ name }}">{{ choices[name][0] }}</label>
      <select id="{{ name }}" name="{{ name }}" required>
        <option value="">Select</option>
        {% for text, code in choices[name][1] %}
        <option value="{{ code }}" {% if values.get(name) == code|string %}selected{% endif %}>{{ text }}</option>
        {% endfor %}
      </select>
      {% else %}
      {% set label, low, high, step = numbers[name] %}
      <label for="{{ name }}">{{ label }}</label>
      <input id="{{ name }}" name="{{ name }}" type="number" required
             min="{{ low }}" max="{{ high }}" step="{{ step }}" value="{{ values.get(name, '') }}">
      {% endif %}
    </div>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  {% if error %}<div class="box error">{{ error }}</div>{% endif %}
  {% if result is not none %}
  <div class="box {{ 'high' if result == 1 else 'low' }}">
    <h2>{{ 'Heart disease predicted' if result == 1 else 'No heart disease predicted' }}</h2>
  </div>
  {% endif %}
  <footer>Demo only. Not a medical diagnosis. Please consult a doctor.</footer>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    if request.method == "POST":
        try:
            row = []
            for name in FEATURES:
                value = float(request.form[name])
                if name in CHOICES:
                    valid = value in [code for _, code in CHOICES[name][1]]
                else:
                    _, low, high, _ = NUMBERS[name]
                    valid = math.isfinite(value) and low <= value <= high
                if not valid:
                    raise ValueError
                row.append(value)
            result = int(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid value."
    return render_template_string(
        PAGE, features=FEATURES, choices=CHOICES, numbers=NUMBERS,
        values=request.form, result=result, error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
