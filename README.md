# Bilingual SMS Spam Detector (Arabic + English)

Mini project — classify SMS as **spam / ham** in Arabic and English, with a Streamlit GUI.

## Data (put the two CSVs in `data/`, they are git-ignored)
| File | Rows | Notes |
|---|---|---|
| `English_SMS.csv` | 119,105 | balanced (~59.9k ham / 59.2k spam); mix of SMS and long e-mails. A balanced sample of 30,000 is used for training. |
| `Arabic_SMS_only.csv` | 1,246 | balanced (623 / 623); machine-translated SMS, some English words left (esp. in spam). |

## Pipeline
1. **Cleaning** (`src/preprocess.py`): lowercase, URL -> `urltoken`, long numbers -> `longnum`, Arabic-Indic digits -> 0-9, Arabic normalization (remove tashkeel/tatweel, unify alef forms, ى -> ي), keep `$ £ € %`, truncate to 500 chars.
2. **Features**: TF-IDF words (1-2 grams) + TF-IDF character n-grams (2-4, `char_wb`) — char n-grams help with rich Arabic morphology.
3. **Models**: Naive Bayes, Logistic Regression, Linear SVM, Random Forest. Stratified 80/20 split (by language + label). Arabic rows weighted x10 during training.
4. **GUI**: `streamlit run app.py` — type an Arabic/English message, get label, confidence, and the words that influenced the decision.

## Run
```
pip install -r requirements.txt
python src/train.py        # trains, writes results/ and models/spam_model.joblib
streamlit run app.py
```

## Results (test set, spam = positive class)
See `results/model_comparison.csv`, `results/language_experiments.csv`, `results/f1_comparison.png`, `results/confusion_matrices.png`.

| model               | test    |   accuracy |   precision |   recall |     f1 |
|:--------------------|:--------|-----------:|------------:|---------:|-------:|
| Naive Bayes         | English |     0.9513 |      0.9544 |   0.948  | 0.9512 |
| Naive Bayes         | Arabic  |     0.948  |      0.959  |   0.936  | 0.9474 |
| Logistic Regression | English |     0.9677 |      0.9718 |   0.9633 | 0.9675 |
| Logistic Regression | Arabic  |     0.956  |      0.9914 |   0.92   | 0.9544 |
| Linear SVM          | English |     0.972  |      0.9781 |   0.9657 | 0.9718 |
| Linear SVM          | Arabic  |     0.952  |      0.9829 |   0.92   | 0.9504 |
| Random Forest       | English |     0.944  |      0.9506 |   0.9367 | 0.9436 |
| Random Forest       | Arabic  |     0.932  |      0.9821 |   0.88   | 0.9283 |

| setup                                       |   accuracy |   precision |   recall |     f1 |
|:--------------------------------------------|-----------:|------------:|---------:|-------:|
| Train English only -> test Arabic           |     0.632  |      1      |   0.264  | 0.4177 |
| Train Arabic only -> test Arabic            |     0.948  |      0.9912 |   0.904  | 0.9456 |
| Combined, no Arabic weight -> test Arabic   |     0.96   |      1      |   0.92   | 0.9583 |
| Combined, Arabic weight x10 -> test Arabic  |     0.956  |      0.9914 |   0.92   | 0.9544 |
| Combined, Arabic weight x10 -> test English |     0.9677 |      0.9718 |   0.9633 | 0.9675 |
