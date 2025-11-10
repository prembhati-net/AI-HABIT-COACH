# AI-HABIT-COACH
An NLP-based productivity app that predicts user consistency using Machine Learning.
AI Habit Coach

A simple yet powerful AI-based productivity app that predicts how consistent a person will be with their habits.
It uses Natural Language Processing (NLP) to analyze text input and a Machine Learning model to calculate a “habit consistency score.”

1) Overview

We all struggle to stay consistent with our goals.
This project aims to bring a data-driven perspective to it — by analyzing how people talk about their habits and goals.
Using text analysis and machine learning, the app predicts how likely someone is to stick to their routine.

2) Tech Stack

Python — core programming

Pandas, NumPy — data handling

NLTK — text preprocessing (tokenization, stopword removal)

Scikit-learn — ML model (Logistic Regression)

TF-IDF Vectorizer — feature extraction

Streamlit — deployment and UI

3) Features

 Clean and process user input text
 Extract meaningful features using TF-IDF
 Predict consistency score using ML
 User-friendly web app built with Streamlit
 Fast, lightweight, and easy to run locally

4) How It Works

The user enters a sentence about their goal or habit (e.g., “I’ll wake up at 6 AM and meditate daily”)

The text is cleaned, tokenized, and vectorized using TF-IDF

A trained Logistic Regression model predicts the user’s consistency level (e.g., High / Medium / Low)

The result is displayed instantly in a simple Streamlit interface

5) How to Run Locally

Clone the repository

git clone https://github.com/yourusername/AI-Habit-Coach.git
cd AI-Habit-Coach


Install dependencies

pip install -r requirements.txt


Run the Streamlit app

streamlit run app.py

5) Key Learnings

Preprocessing is 80% of machine learning — clean data = good predictions

TF-IDF + simple models can perform surprisingly well

Streamlit makes deployment ridiculously easy for prototypes

Learned how to connect NLP, ML, and UI into one working pipeline

6) Future Improvements

Upgrade to transformer-based models (e.g., BERT for better text understanding)

Add user authentication and progress tracking

Deploy the app publicly using Streamlit Cloud

 Connect with Me....

If you’d like to give feedback or collaborate, feel free to reach out!
LinkedIn: www.linkedin.com/in/prembhati
Email: 2004prembhati@gmail.com

#MachineLearning #DataScience #Python #NLP #Streamlit #AIProjects
