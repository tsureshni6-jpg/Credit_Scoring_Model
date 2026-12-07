from pathlib import Path
import json, joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"data"/"credit_data.csv"
MODEL_DIR, STATIC = ROOT/"models", ROOT/"static"
MODEL_DIR.mkdir(exist_ok=True); STATIC.mkdir(exist_ok=True)
NUM = ["age","monthly_income","loan_amount","existing_debt","employment_years",
       "payment_delays","credit_history_years","savings_balance","existing_loans"]
CAT = ["employment_type"]
FEATURES = NUM + CAT

def main():
    if not DATA.exists():
        raise FileNotFoundError("Dataset missing. Run python generate_data.py")
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["creditworthy"]
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    prep = ColumnTransformer([
        ("num", Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]), NUM),
        ("cat", Pipeline([("fill",SimpleImputer(strategy="most_frequent")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore"))]), CAT)
    ])
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500,class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6,class_weight="balanced",random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=250,max_depth=10,
            class_weight="balanced",random_state=42,n_jobs=-1)
    }
    scores, models = {}, {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep",prep),("classifier",clf)])
        pipe.fit(Xtr,ytr)
        pred, prob = pipe.predict(Xte), pipe.predict_proba(Xte)[:,1]
        scores[name] = {
            "accuracy":round(float(accuracy_score(yte,pred)),4),
            "precision":round(float(precision_score(yte,pred,zero_division=0)),4),
            "recall":round(float(recall_score(yte,pred,zero_division=0)),4),
            "f1_score":round(float(f1_score(yte,pred,zero_division=0)),4),
            "roc_auc":round(float(roc_auc_score(yte,prob)),4)}
        models[name] = pipe
        print(name, scores[name])
    best = max(scores, key=lambda k:scores[k]["roc_auc"])
    model = models[best]
    joblib.dump(model,MODEL_DIR/"credit_scoring_model.joblib")
    pred, prob = model.predict(Xte), model.predict_proba(Xte)[:,1]
    report = classification_report(yte,pred,target_names=["Higher Risk","Good Credit"],output_dict=True)
    (MODEL_DIR/"metrics.json").write_text(json.dumps({
        "best_model":best,"results":scores,"classification_report":report,
        "test_rows":int(len(Xte))},indent=2),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(5,4))
    ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=["Higher Risk","Good Credit"],cmap="Blues",ax=ax)
    fig.tight_layout(); fig.savefig(STATIC/"confusion_matrix.png",dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4))
    RocCurveDisplay.from_predictions(yte,prob,ax=ax); fig.tight_layout()
    fig.savefig(STATIC/"roc_curve.png",dpi=140); plt.close(fig)
    print(f"Training complete. Best model: {best}")
if __name__ == "__main__": main()
