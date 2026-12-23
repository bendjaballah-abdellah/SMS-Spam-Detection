"""Train + compare models on English + Arabic SMS spam. Run: python src/train.py"""
import time, json, sys, os
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import hstack
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import clean_text

SEED, EN_SAMPLE = 42, 30000
AR_W = 10  # extra weight for Arabic rows (they are ~4% of the training set)

# ---------- 1. Load ----------
ar = pd.read_csv("data/Arabic_SMS_only.csv", encoding="utf-8-sig")
en = pd.read_csv("data/English_SMS.csv", encoding="utf-8-sig")
en = pd.concat([g.sample(EN_SAMPLE // 2, random_state=SEED) for _, g in en.groupby("classification")])
df = pd.concat([en, ar], ignore_index=True)
df["y"] = (df.classification == "spam").astype(int)
df["clean"] = df.sms_text.map(clean_text)
df = df[df.clean.str.len() > 0].reset_index(drop=True)
print(df.groupby(["language", "classification"]).size())

# ---------- 2. Split (stratified by language+label) ----------
tr, te = train_test_split(df, test_size=0.2, random_state=SEED,
                          stratify=df.language + df.classification)
te_ar, te_en = te[te.language == "Arabic"], te[te.language == "English"]

# ---------- 3. Features: word + char n-grams ----------
word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True)
char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, max_features=80000, sublinear_tf=True)
def feats(texts):
    return hstack([word.transform(texts), char.transform(texts)]).tocsr()
t0 = time.time()
Xtr = hstack([word.fit_transform(tr.clean), char.fit_transform(tr.clean)]).tocsr()
print("features", Xtr.shape, round(time.time() - t0), "s", flush=True)
Xte_ar, Xte_en = feats(te_ar.clean), feats(te_en.clean)
w_ar = np.where(tr.language == "Arabic", AR_W, 1.0)

def metrics(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=pr, recall=rc, f1=f1)

# ---------- 4. Compare 4 models (trained on combined) ----------
kbest = SelectKBest(chi2, k=5000).fit(Xtr, tr.y)
models = {
    "Naive Bayes": (MultinomialNB(alpha=0.1), False),
    "Logistic Regression": (LogisticRegression(C=10, max_iter=2000), False),
    "Linear SVM": (LinearSVC(C=1.0), False),
    "Random Forest": (RandomForestClassifier(n_estimators=60, n_jobs=-1, random_state=SEED), True),
}
rows, fitted = [], {}
for name, (m, use_sel) in models.items():
    f = (lambda X: kbest.transform(X)) if use_sel else (lambda X: X)
    t0 = time.time()
    try: m.fit(f(Xtr), tr.y, sample_weight=w_ar)
    except TypeError: m.fit(f(Xtr), tr.y)
    secs = time.time() - t0
    fitted[name] = (m, f)
    for lang, X, d in [("English", Xte_en, te_en), ("Arabic", Xte_ar, te_ar)]:
        rows.append(dict(model=name, test=lang, train_sec=round(secs, 1), **metrics(d.y, m.predict(f(X)))))
    print(name, "done", round(secs), "s", flush=True)
res = pd.DataFrame(rows).round(4)
res.to_csv("results/model_comparison.csv", index=False)
print(res.to_string(), flush=True)

# ---------- 5. Language-mixing experiments (Logistic Regression) ----------
exp = []
def lr(): return LogisticRegression(C=10, max_iter=2000)
en_mask = (tr.language == "English").values
m = lr().fit(Xtr[en_mask], tr.y[en_mask])
exp.append(dict(setup="Train English only -> test Arabic", **metrics(te_ar.y, m.predict(Xte_ar))))
m = lr().fit(Xtr[~en_mask], tr.y[~en_mask])
exp.append(dict(setup="Train Arabic only -> test Arabic", **metrics(te_ar.y, m.predict(Xte_ar))))
m = lr().fit(Xtr, tr.y)
exp.append(dict(setup="Combined, no Arabic weight -> test Arabic", **metrics(te_ar.y, m.predict(Xte_ar))))
m = lr().fit(Xtr, tr.y, sample_weight=w_ar)
exp.append(dict(setup=f"Combined, Arabic weight x{AR_W} -> test Arabic", **metrics(te_ar.y, m.predict(Xte_ar))))
exp.append(dict(setup=f"Combined, Arabic weight x{AR_W} -> test English", **metrics(te_en.y, m.predict(Xte_en))))
pd.DataFrame(exp).round(4).to_csv("results/language_experiments.csv", index=False)
print(pd.DataFrame(exp).round(4).to_string(), flush=True)

# ---------- 6. Shortcut check ----------
arc = ar.copy(); arc["y"] = (arc.classification == "spam").astype(int)
arc["has_latin"] = arc.sms_text.str.count(r"[A-Za-z]") >= 5
shortcut = accuracy_score(arc.y, arc.has_latin.astype(int))
print("Arabic accuracy using ONLY 'has >=5 Latin letters':", round(shortcut, 3))
json.dump({"arabic_latin_shortcut_accuracy": round(shortcut, 4)}, open("results/shortcut_check.json", "w"))

# ---------- 7. 5-fold CV on Arabic only ----------
cv = []
a = df[df.language == "Arabic"].reset_index(drop=True)
for i, j in StratifiedKFold(5, shuffle=True, random_state=SEED).split(a, a.y):
    w2 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    A = hstack([w2.fit_transform(a.clean[i]), c2.fit_transform(a.clean[i])]).tocsr()
    B = hstack([w2.transform(a.clean[j]), c2.transform(a.clean[j])]).tocsr()
    cv.append(metrics(a.y[j], lr().fit(A, a.y[i]).predict(B))["f1"])
print("Arabic-only 5-fold CV F1: %.4f +- %.4f" % (np.mean(cv), np.std(cv)))
json.dump({"cv_f1_mean": float(np.mean(cv)), "cv_f1_std": float(np.std(cv))}, open("results/arabic_cv.json", "w"))

# ---------- 8. Plots ----------
plt.figure(figsize=(7, 4))
sns.barplot(data=res, x="model", y="f1", hue="test"); plt.ylim(0.5, 1.02)
plt.title("F1 (spam) per model and language"); plt.xticks(rotation=15); plt.tight_layout()
plt.savefig("results/f1_comparison.png", dpi=150); plt.close()

best_name = "Logistic Regression"; best, f = fitted[best_name]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a_, (lang, X, d) in zip(ax, [("English", Xte_en, te_en), ("Arabic", Xte_ar, te_ar)]):
    sns.heatmap(confusion_matrix(d.y, best.predict(X)), annot=True, fmt="d", cmap="Blues",
                xticklabels=["ham", "spam"], yticklabels=["ham", "spam"], ax=a_)
    a_.set_title(f"{best_name} - {lang}"); a_.set_xlabel("predicted"); a_.set_ylabel("true")
plt.tight_layout(); plt.savefig("results/confusion_matrices.png", dpi=150); plt.close()

wn = len(word.get_feature_names_out()); coef = best.coef_[0][:wn]; wnames = word.get_feature_names_out()
pd.DataFrame({"top_spam_words": wnames[np.argsort(-coef)[:25]],
              "top_ham_words": wnames[np.argsort(coef)[:25]]}).to_csv("results/top_words.csv", index=False)

# ---------- 9. Save model for the GUI ----------
joblib.dump({"word": word, "char": char, "model": best}, "models/spam_model.joblib")
print("saved model")
