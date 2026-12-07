from pathlib import Path
import json, joblib
import pandas as pd
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT/"models"/"credit_scoring_model.joblib"
METRICS_FILE = ROOT/"models"/"metrics.json"
app = Flask(__name__)
model = joblib.load(MODEL_FILE) if MODEL_FILE.exists() else None

@app.route("/", methods=["GET","POST"])
def home():
    defaults = {"age":"30","monthly_income":"50000","loan_amount":"200000",
        "existing_debt":"50000","employment_years":"5","payment_delays":"0",
        "credit_history_years":"4","savings_balance":"50000","existing_loans":"1",
        "employment_type":"Salaried"}
    values, result, error = defaults.copy(), None, None
    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            if model is None: raise RuntimeError("Model missing. Run python train.py first.")
            numeric = ["age","monthly_income","loan_amount","existing_debt","employment_years",
                "payment_delays","credit_history_years","savings_balance","existing_loans"]
            row = {k:float(request.form[k]) for k in numeric}
            row["employment_type"] = request.form["employment_type"]
            if not 18 <= row["age"] <= 100: raise ValueError("Age must be between 18 and 100.")
            if any(row[k] < 0 for k in numeric if k != "age"): raise ValueError("Values cannot be negative.")
            if row["payment_delays"] > 30 or row["existing_loans"] > 20:
                raise ValueError("Please enter a reasonable number of delays and loans.")
            sample = pd.DataFrame([row])
            pred = int(model.predict(sample)[0])
            prob = float(model.predict_proba(sample)[0][1])*100
            result = {"label":"Good Credit Profile" if pred else "Higher Credit Risk",
                      "probability":round(prob,1),"good":bool(pred),
                      "risk":"Lower" if pred else "Higher"}
        except (ValueError,KeyError,RuntimeError) as e: error = str(e)
        except Exception: error = "Could not process the values. Please check and try again."
    metrics = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else None
    return render_template("index.html",values=values,result=result,error=error,metrics=metrics)

if __name__ == "__main__":
    app.run(debug=True)
