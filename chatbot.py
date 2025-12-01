import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from textblob import TextBlob
df = pd.read_csv("dataset.csv")
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["intent"]
model = LogisticRegression()
model.fit(X, y)
def get_intent(user_text):
    X_test = vectorizer.transform([user_text])
    prediction = model.predict(X_test)[0]
    return prediction
def get_sentiment(user_text):
    sentiment = TextBlob(user_text).sentiment.polarity
    if sentiment > 0.1:
        return "positive"
    elif sentiment < -0.1:
        return "negative"
    else:
        return "neutral"
def respond(intent):
    responses = {
        "greeting": "Hello! How can I help you?",
        "ask_name": "I'm an AI chatbot created by Naoures Henaien 😊",
        "goodbye": "Goodbye! Have a great day!",
        "ask_weather": "I can’t check real weather yet, but it's always sunny with AI! 😄",
        "ask_joke": "Why did the computer go to the doctor? Because it had a virus!",
        "smalltalk": "I'm good, thank you! What about you?",
        "emotion_positive": "I'm happy to hear that! 😊",
        "emotion_negative": "I'm sorry you're feeling that way 💔, I'm here if you want to talk.",
    }
    return responses.get(intent, "Sorry, I didn't understand that 😅.")
st.title(" AI Chatbot with NLP + Sentiment Analysis")
st.write("By: Naoures Henaien")
user_input = st.text_input("Write your message:")
if st.button("Send"):
    intent = get_intent(user_input)
    sentiment = get_sentiment(user_input)
    answer = respond(intent)
    st.write(f"**Intent detected:** {intent}")
    st.write(f"**Sentiment:** {sentiment}")
    st.write("---")
    st.write(f"**Chatbot:** {answer}")