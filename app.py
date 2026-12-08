import pickle
import pandas as pd
import streamlit as st

model = pickle.load(open("model.pkl", "rb"))
info = pickle.load(open("info.pkl", "rb"))

st.title("IPL Win Predictor")

bat = st.selectbox("Batting team", info["teams"])
bowl = st.selectbox("Bowling team", [t for t in info["teams"] if t != bat])
city = st.selectbox("City", info["cities"])

target = st.number_input("Target", value=180)
score = st.number_input("Current score", value=90)
overs = st.number_input("Overs done", value=10)
wickets = st.number_input("Wickets gaye", value=3)

if st.button("Predict"):
    runs_left = target - score
    balls_left = 120 - overs * 6
    wickets_left = 10 - wickets
    rrr = runs_left * 6 / balls_left

    row = pd.DataFrame({
        "batting_team": [bat],
        "bowling_team": [bowl],
        "city": [city],
        "runs_left": [runs_left],
        "balls_left": [balls_left],
        "wickets_left": [wickets_left],
        "target": [target],
        "rrr": [rrr],
    })

    prob = model.predict_proba(row)[0]
    st.write(bat, ":", round(prob[1] * 100, 1), "%")
    st.write(bowl, ":", round(prob[0] * 100, 1), "%")
