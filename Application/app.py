"""Streamlit GUI. Run: streamlit run app.py"""
import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict import load, predict, top_contributions

st.set_page_config(page_title="SMS Spam Detector (AR/EN)", page_icon="📩")
st.title("📩 SMS Spam Detector — العربية / English")

@st.cache_resource
def get_model():
    return load()

bundle = get_model()
examples = {
    "—": "",
    "English spam": "WINNER!! You have won a free prize. Call now to claim your reward",
    "English ham": "Are we still meeting for lunch tomorrow?",
    "رسالة عشوائية (spam)": "مبروك! لقد ربحت جائزة مجانية، اضغط على الرابط الآن لاستلامها",
    "رسالة عادية (ham)": "هل سنلتقي غدا في الجامعة بعد المحاضرة؟",
}
choice = st.selectbox("Examples / أمثلة", list(examples))
text = st.text_area("Message / الرسالة", value=examples[choice], height=120)

if st.button("Analyse / تحليل", type="primary") and text.strip():
    r = predict(bundle, text)
    spam = r["label"] == "spam"
    conf = r["spam_prob"] if spam else 1 - r["spam_prob"]
    (st.error if spam else st.success)(f"{'🚫 SPAM' if spam else '✅ HAM (normal)'} — confidence {conf:.1%}")
    st.progress(r["spam_prob"], text=f"Spam probability: {r['spam_prob']:.1%}")
    st.subheader("Words that influenced the decision")
    for w, v in top_contributions(bundle, text):
        st.write(f"{'🔴 spam' if v > 0 else '🟢 ham'}  `{w}`  ({v:+.2f})")
    st.caption("Model: TF-IDF (word + char n-grams) + Logistic Regression, trained on English + Arabic SMS.")
