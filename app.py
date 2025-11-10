import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import nltk
from nltk.corpus import stopwords
import re
import random

# Download stopwords
nltk.download('stopwords')

# -------------------------------
# 1️⃣ Data & Model Preparation
# -------------------------------
data = {
    'goal': [
        "I want to wake up early every day",
        "I will go to the gym regularly",
        "I will meditate daily",
        "I want to study 3 hours daily",
        "I want to stop using my phone too much",
        "I want to eat junk food less",
        "I want to read one book every month",
        "I will learn data science",
        "I want to quit smoking",
        "I will start journaling every night"
    ],
    'consistency_score': [8, 9, 8, 7, 5, 6, 8, 7, 4, 8]
}

df = pd.DataFrame(data)

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

df['clean_goal'] = df['goal'].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_goal'])
y = df['consistency_score']

model = LogisticRegression()
model.fit(X, y)

# -------------------------------
# 2️⃣ Helper Functions
# -------------------------------
def predict_consistency(user_goal):
    cleaned = clean_text(user_goal)
    vectorized = vectorizer.transform([cleaned])
    score = model.predict(vectorized)[0]

    if score >= 8:
        advice = random.choice([
            "🔥 You’ve got the mindset of a high performer. Stick to a schedule.",
            "This goal fits your personality — just start small and track progress.",
            "You're consistent by nature. Focus on discipline, not motivation."
        ])
    elif score >= 5:
        advice = random.choice([
            "You have potential, but you’ll need structure. Try habit stacking.",
            "Set a fixed time daily and remove distractions.",
            "Start small — 5 minutes daily is enough to build momentum."
        ])
    else:
        advice = random.choice([
            "Your goal seems emotionally driven. Define a clear reason behind it.",
            "Pair this habit with a reward system to keep yourself hooked.",
            "You might struggle with consistency. Track your wins daily."
        ])
    
    return score, advice

if "progress_data" not in st.session_state:
    st.session_state.progress_data = {}
progress_data = st.session_state.progress_data

def ai_habit_coach(habit_text):
    # Step 1: Clean and vectorize
    cleaned = clean_text(habit_text)
    X_input = vectorizer.transform([cleaned])

    # Step 2: Predict consistency score
    predicted_score = model.predict(X_input)[0]

    # Step 3: Generate adaptive advice
    if any(word in habit_text.lower() for word in ["try", "maybe", "start", "hope"]):
        advice = "Stop trying and start committing. Clarity beats motivation."
    elif any(word in habit_text.lower() for word in ["every day", "daily", "morning", "workout", "discipline"]):
        advice = "Solid. Keep consistency > intensity. You’re building momentum."
    elif any(word in habit_text.lower() for word in ["tired", "lazy", "can't", "stuck"]):
        advice = "Forget motivation. Start with micro-habits today — even 5 mins count."
    else:
        if predicted_score < 4:
            advice = "You’re overthinking this. Make the goal smaller and start now."
        elif predicted_score < 7:
            advice = "Good base. Stay accountable — track progress daily."
        else:
            advice = "You’ve got the mindset of a high performer. Stick to the routine."

    return predicted_score, advice

def update_progress(user_name, goal, progress):
    if user_name not in progress_data:
        progress_data[user_name] = []
    progress_data[user_name].append({
        "goal": goal,
        "progress": progress
    })

def suggest_next_action(user_name):
    if user_name not in progress_data:
        return "No data yet. Start tracking your habits!"
    
    avg_progress = np.mean([entry['progress'] for entry in progress_data[user_name]])

    if avg_progress >= 80:
        suggestion = random.choice([
            "🔥 You're crushing it! Add a new challenge to push limits.",
            "You're on track — consider tracking consistency over longer periods.",
            "You’ve built strong habits. Focus on refining quality now."
        ])
    elif avg_progress >= 50:
        suggestion = random.choice([
            "You’re doing decent. Try reducing distractions for the next 3 days.",
            "Add a mini reward system to stay motivated.",
            "Focus on building streaks — 3 days of perfect execution will raise your average fast."
        ])
    else:
        suggestion = random.choice([
            "You’re struggling — try breaking your goal into smaller sub-goals.",
            "Start with 10-minute habits instead of full sessions.",
            "Reduce friction. Prepare your environment before starting your task."
        ])
    
    return suggestion

# -------------------------------
# 3️⃣ Streamlit App UI
# -------------------------------
st.set_page_config(page_title="AI Habit Coach", page_icon="💪", layout="centered")
   
st.title("💪 AI Habit Coach")
st.write("Your personal AI assistant for building unstoppable habits.")

user_name = st.text_input("Enter your name:")
user_goal = st.text_input("Describe your goal (e.g., I want to wake up early):")

with st.sidebar:
    st.header("👤 User Info")
    st.write(f"**Name:** {user_name if user_name else 'Guest'}")
    st.write("Track, analyze, and improve your habits daily.")
    
st.markdown("---")
if st.button("Analyze My Goal"):
    if user_goal.strip() != "":
        score, advice = ai_habit_coach(user_goal)
        st.subheader(f"Predicted Consistency Score: {score}/10")
        st.info(advice)
    else:
        st.warning("Please enter a goal first!")

st.markdown("---")

st.subheader("📊 Track Your Progress")
habit = st.text_input("Which habit are you updating progress for?")
progress = st.slider("How much have you completed today? (%)", 0, 100, 0)
st.markdown("---")
if st.button("Update Progress"):
    if user_name and habit:
        update_progress(user_name, habit, progress)
        st.success(f"Progress updated for {user_name}! ✅")
    else:
        st.warning("Please enter your name and habit first.")
st.markdown("---")
if st.button("Show Suggestions"):
    if user_name:
        suggestion = suggest_next_action(user_name)
        st.info(suggestion)
    else:
        st.warning("Enter your name to get habit suggestions!")
st.markdown("---")
if user_name in progress_data:
    st.markdown("### 📈 Your Habit Progress")
    user_df = pd.DataFrame(progress_data[user_name])
    st.dataframe(user_df)

