# PhishGuard AI 🛡️

A beginner machine-learning web app that predicts whether an email appears safe or phishing-related.

## Features

- Classifies emails as safe or phishing
- Shows phishing probability
- Highlights phishing-related words learned by the model
- Includes safe and suspicious example messages
- Built with Streamlit and scikit-learn

## ML workflow

Email text → TF-IDF text features → Multinomial Naive Bayes → Prediction and probability

## Tech stack

- Python
- Streamlit
- scikit-learn
- pandas
- joblib

## Run locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
