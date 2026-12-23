import os, sys, joblib
from scipy.sparse import hstack
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import clean_text

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "spam_model.joblib")

def load():
    return joblib.load(MODEL_PATH)

def predict(bundle, text):
    c = clean_text(text)
    X = hstack([bundle["word"].transform([c]), bundle["char"].transform([c])]).tocsr()
    p = float(bundle["model"].predict_proba(X)[0, 1])
    return {"label": "spam" if p >= 0.5 else "ham", "spam_prob": p}

def top_contributions(bundle, text, n=6):
    """Words that pushed the decision most (coef * tfidf) - for explainability."""
    c = clean_text(text)
    Xw = bundle["word"].transform([c])
    coef = bundle["model"].coef_[0][: Xw.shape[1]]
    names = bundle["word"].get_feature_names_out()
    idx = Xw.nonzero()[1]
    contrib = sorted(((names[i], float(coef[i] * Xw[0, i])) for i in idx), key=lambda t: -abs(t[1]))
    return contrib[:n]
