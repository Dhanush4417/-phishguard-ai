import joblib
import streamlit as st

st.set_page_config(page_title="PhishGuard AI", page_icon="🛡️")

# Load trained machine-learning model
model = joblib.load("models/phishguard_model.joblib")


def get_risk_words(text):
    """
    Finds words in this email that the model learned
    are more associated with phishing than safe emails.
    """
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    text_vector = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()

    phishing_index = list(classifier.classes_).index("phishing")
    safe_index = list(classifier.classes_).index("safe")

    # Compare how strongly each word belongs to phishing vs safe emails
    word_scores = (
        classifier.feature_log_prob_[phishing_index]
        - classifier.feature_log_prob_[safe_index]
    )

    present_word_indexes = text_vector.nonzero()[1]

    risk_words = []

    for index in present_word_indexes:
        if word_scores[index] > 0:
            risk_words.append((word_scores[index], feature_names[index]))

    risk_words.sort(reverse=True)

    return [word for score, word in risk_words[:5]]


st.title("🛡️ PhishGuard AI")
st.write("Use machine learning to identify suspicious emails.")

st.caption("Educational project only — never use it as real security software.")

# Sample email buttons
col1, col2 = st.columns(2)

with col1:
    if st.button("⚠️ Load suspicious example"):
        st.session_state["subject"] = "URGENT: Verify your account now"
        st.session_state["email_body"] = (
            "Dear customer, your account will be suspended. "
            "Click this link immediately to verify your password."
        )

with col2:
    if st.button("✅ Load safe example"):
        st.session_state["subject"] = "Team meeting tomorrow"
        st.session_state["email_body"] = (
            "Hello team, the project meeting is scheduled for tomorrow at 3 PM. "
            "Please check the calendar invite for details."
        )

# Email input
subject = st.text_input(
    "Email subject",
    placeholder="Example: URGENT: Verify your account now",
    key="subject"
)

email_body = st.text_area(
    "Email content",
    height=220,
    placeholder="Paste an email message here...",
    key="email_body"
)

if st.button("Scan email for risks", type="primary"):
    if not subject or not email_body:
        st.warning("Please enter both the subject and email content.")

    else:
        # Combine subject and body before prediction
        email_text = subject + " " + email_body

        prediction = model.predict([email_text])[0]

        probabilities = model.predict_proba([email_text])[0]
        classes = model.classes_

        phishing_index = list(classes).index("phishing")
        phishing_probability = probabilities[phishing_index] * 100

        st.divider()
        st.subheader("ML security analysis")

        if prediction == "phishing":
            st.error("⚠️ High-risk email detected")
        else:
            st.success("✅ This email looks relatively safe")

        st.metric(
            "Phishing probability",
            f"{phishing_probability:.1f}%"
        )

        # Visual confidence bar
        st.progress(int(phishing_probability))

        # Model explanation
        risk_words = get_risk_words(email_text)

        st.subheader("Why the model flagged this email")

        if risk_words:
            for word in risk_words:
                st.warning(
                    f'`{word}` is a word the model learned from phishing examples.'
                )
        else:
            st.info(
                "No strong phishing-related words were found in the small training dataset."
            )

        if prediction == "phishing":
            st.write("**Recommended action:** Do not click links or share passwords.")
        else:
            st.write("**Recommended action:** Still check the sender and links carefully.")