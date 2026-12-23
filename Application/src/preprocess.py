"""Text cleaning for Arabic + English SMS."""
import re
import unicodedata

AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
URL = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.(com|net|org|info|biz|ly|co|uk)\b\S*)", re.I)
LONG_NUM = re.compile(r"\d{5,}")
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
MAX_LEN = 500  # some "SMS" rows are huge emails; truncate for speed


def normalize_arabic(t: str) -> str:
    t = AR_DIACRITICS.sub("", t)          # remove tashkeel
    t = t.replace("\u0640", "")           # remove tatweel
    t = re.sub("[إأآٱ]", "ا", t)          # unify alef forms
    t = t.replace("ى", "ي")               # alef maqsura -> ya
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)  # squeeze letters repeated 3+ times
    return t


def clean_text(text) -> str:
    t = str(text)[:MAX_LEN]
    t = unicodedata.normalize("NFKC", t).translate(DIGITS)
    t = URL.sub(" urltoken ", t)
    t = t.lower()
    t = normalize_arabic(t)
    t = LONG_NUM.sub(" longnum ", t)
    t = re.sub(r"[^\w\s$£€%]", " ", t)    # keep currency/percent symbols
    return re.sub(r"\s+", " ", t).strip()
