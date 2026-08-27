from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Example emails for our beginner training dataset
emails = [
    "Meeting moved to 3 PM tomorrow. Please join using the usual calendar link.",
    "Your order has been shipped. Track it from your account on our website.",
    "Here are the notes from today's team meeting.",
    "Your monthly electricity bill is now available in the customer portal.",
    "Reminder: your doctor appointment is scheduled for Friday.",
    "Thank you for applying. We will contact you after reviewing your application.",
    "Your password was changed successfully from your account settings.",
    "The project files are available in our shared company drive.",
    "Happy birthday! Wishing you a wonderful day.",
    "Your library book is due next week.",

    "URGENT: Your account will be suspended. Verify now.",
    "You have won a prize. Click here immediately to claim your reward.",
    "Verify your bank account within 24 hours or access will be blocked.",
    "Dear customer, confirm your password using the link below.",
    "Your payment failed. Update your card details now.",
    "Congratulations! You were selected for a cash reward.",
    "Security alert: click this link to avoid account suspension.",
    "Act now to receive your exclusive limited-time offer.",
    "We detected unusual activity. Login immediately to secure your account.",
    "Claim your free gift card before this offer expires."
]

# safe = normal email, phishing = suspicious email
labels = [
    "safe", "safe", "safe", "safe", "safe",
    "safe", "safe", "safe", "safe", "safe",

    "phishing", "phishing", "phishing", "phishing", "phishing",
    "phishing", "phishing", "phishing", "phishing", "phishing"
]

# TF-IDF converts words into numbers.
# Naive Bayes learns patterns from those numbers.
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", MultinomialNB())
])

# Train the model
model.fit(emails, labels)

# Create a folder to store the trained model
Path("models").mkdir(exist_ok=True)

# Save the model file
joblib.dump(model, "models/phishguard_model.joblib")

print("Model trained successfully!")
print("Saved model at: models/phishguard_model.joblib")