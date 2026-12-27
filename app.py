import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="CyberShield AI", page_icon="🛡️", layout="wide")
st.markdown("""<style>
.stApp {background: linear-gradient(160deg,#0b1437,#1e1b4b 60%,#3b0764); color:#f1f5f9;}
h1,h2,h3,p,label,li {color:#f1f5f9 !important;}
.stButton button {background:#6d28d9; color:white; border:0;}
[data-testid="stSidebar"] {background:#0b1437;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def train():
    data = pd.read_csv("data.csv")
    tr, va, te = [data[data.split == s] for s in ("train", "validation", "test")]
    best = None
    for c in (1, 3, 10):  # choose the setting using validation data only
        model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
            LogisticRegression(C=c, max_iter=1000))
        model.fit(tr.text, tr.label)
        score = f1_score(va.label, model.predict(va.text))
        if best is None or score > best[0]:
            best = (score, model)
    return best[1], te


model, test = train()

# Warning signs: (name, words to look for, advice)
SIGNS = [
    ("Asks for secret information", r"\b(otp|password|pin|cnic|code|bank details|card details)\b|او ٹی پی|پاس ورڈ|پن|کوڈ|شناختی",
     "Never share OTPs, PINs or passwords."),
    ("Creates urgency", r"\b(urgent|urgently|immediately|now|today|quickly|foran|jaldi|abhi)\b|فوراً|جلدی",
     "Stop and check before you act."),
    ("Asks for money", r"\b(fee|fees|deposit|payment|charges|send money|rupees|rupay|paise|easypaisa|gift cards?)\b|فیس|پیسے|روپے|چارجز",
     "Do not send money until you verify the person."),
    ("Promises a reward", r"\b(won|prize|congratulations|free|grant|inaam|mubarak ho aap)\b|انعام",
     "Be careful with prizes you did not apply for."),
    ("Contains a link", r"https?://\S+|www\.\S+|\b(link|click)\b|لنک",
     "Do not open it. Visit the official website yourself."),
]


def language(text):
    if re.search(r"[\u0600-\u06FF]", text):
        return "Urdu"
    roman = {"aap", "hai", "karein", "bhejein", "ka", "ke", "mein", "apna", "kal", "nahi"}
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "Roman Urdu" if len(words & roman) >= 2 else "English"


def analyze(text):
    prob = model.predict_proba([text])[0][1]
    found = []
    for name, pattern, advice in SIGNS:
        hits = [m.group(0) for m in re.finditer(pattern, text, re.IGNORECASE)]
        if hits:
            found.append((name, sorted(set(hits)), advice))
    if prob >= 0.65 or len(found) >= 2:
        risk = "High"
    elif prob >= 0.45 or found:
        risk = "Medium"
    else:
        risk = "Low"
    return risk, prob, found


if "history" not in st.session_state:
    st.session_state.history = []  # only results are kept, never the messages

st.title("🛡️ CyberShield AI")
page = st.sidebar.radio("Menu", ["Analyze", "Scam Library", "Quiz", "Dashboard", "About"])

if page == "Analyze":
    st.write("Paste a suspicious message. Remove real OTPs, passwords and ID numbers first.")
    text = st.text_area("Message (English, Urdu or Roman Urdu)", height=140)
    if st.button("Analyze Message"):
        if not text.strip():
            st.info("Please paste a message first.")
        else:
            risk, prob, found = analyze(text)
            st.session_state.history.append(
                {"risk": risk, "language": language(text), "signs": [f[0] for f in found]})
            box = {"High": st.error, "Medium": st.warning, "Low": st.info}[risk]
            box(f"{risk} risk. Model scam score: {prob:.0%} (an estimate, not proof)")
            for name, hits, advice in found:
                st.subheader(name)
                st.write("Found: " + ", ".join(hits))
                st.write("What to do: " + advice)
            if not found:
                st.write("No common warning words were found. This does not mean the message is safe.")

elif page == "Scam Library":
    topics = {
        "Phishing": ("Links asking you to log in", "Type the official address yourself"),
        "Fake scholarships": ("Fees to confirm a seat", "Check the university's own website"),
        "Fake jobs": ("Pay before joining, no interview", "Never pay to get a job"),
        "Shopping fraud": ("Very low price, advance payment", "Use trusted sellers"),
        "Impersonation": ("A 'friend' on a new number wants money", "Call their old number"),
        "OTP and password scams": ("Someone asks for your code", "Never share it"),
        "Financial fraud": ("Caller claims to be your bank", "Hang up and call the bank"),
        "Identity theft": ("Requests for CNIC or photos", "Share only with trusted organisations"),
    }
    for name, (sign, tip) in topics.items():
        with st.expander(name):
            st.write("Warning sign: " + sign)
            st.write("Prevention: " + tip)

elif page == "Quiz":
    questions = [
        ("Your bank calls and asks for your OTP. What do you do?", ["Share it", "Refuse and hang up"], 1),
        ("Which password is strongest?", ["12345678", "suhab2008", "Mango!River7-Kite"], 2),
        ("A job asks for a fee before joining. This is:", ["Normal", "A warning sign"], 1),
        ("What should be private on social media?", ["Your CNIC", "Your favourite colour"], 0),
    ]
    answers = [st.radio(q, o, index=None, key=q) for q, o, _ in questions]
    if st.button("Check my answers"):
        score = sum(a == o[r] for a, (_, o, r) in zip(answers, questions))
        st.success(f"You scored {score} out of {len(questions)}")

elif page == "Dashboard":
    history = st.session_state.history
    st.subheader("This visit")
    st.metric("Messages analyzed", len(history))
    if history:
        frame = pd.DataFrame(history)
        st.write("Risk levels")
        st.bar_chart(frame.risk.value_counts())
        st.write("Languages")
        st.bar_chart(frame.language.value_counts())
        signs = frame.signs.explode().dropna()
        if len(signs):
            st.write("Common warning signs")
            st.bar_chart(signs.value_counts())
    st.subheader("Model test results")
    st.caption(f"Offline test on only {len(test)} synthetic messages. This is NOT real-world accuracy. "
               "It measures the model alone, without the warning-sign rules.")
    pred = model.predict(test.text)
    cols = st.columns(4)
    for col, (name, fn) in zip(cols, [("Accuracy", accuracy_score), ("Precision", precision_score),
                                      ("Recall", recall_score), ("F1", f1_score)]):
        col.metric(name, f"{fn(test.label, pred):.0%}")
    st.write("Confusion matrix")
    st.table(pd.DataFrame(confusion_matrix(test.label, pred, labels=[0, 1]),
                          index=["Actually normal", "Actually scam"],
                          columns=["Predicted normal", "Predicted scam"]))

else:
    st.write("CyberShield AI is an educational prototype that helps people in Pakistan notice online scams.")
    st.write("It uses TF-IDF and Logistic Regression with simple warning-sign rules.")
    st.write("Limits: very small synthetic dataset, weak language coverage, and it can be wrong in both directions.")

st.markdown("---")
st.caption("Educational prototype, not a certified security product. Messages are processed by the hosting "
           "server and are not saved by this app. Links are never opened.")
