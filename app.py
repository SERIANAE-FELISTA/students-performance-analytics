import joblib
import pandas as pd
import streamlit as st

from train import FEATURES  # importing also (re)builds the data and model

df = pd.read_csv("students.csv")
model = joblib.load("model.joblib")

st.title("Student Performance Analytics")
st.caption("Uses synthetic data for demonstration.")
st.metric("Pass rate", f"{df.passed.mean():.0%}")
st.subheader("Average by outcome (0 = fail, 1 = pass)")
st.bar_chart(df.groupby("passed")[FEATURES].mean().T, stack=False)

st.subheader("Predict a student")
values = {
    "attendance": st.slider("Attendance %", 0, 100, 75),
    "study_hours": st.slider("Study hours per week", 0, 30, 10),
    "assignment_avg": st.slider("Assignment average", 0, 100, 60),
    "midterm": st.slider("Midterm score", 0, 100, 55),
}
prob = model.predict_proba(pd.DataFrame([values]))[0, 1]
st.metric("Chance of passing", f"{prob:.0%}")

st.subheader("Recommendations")
tips = []
if values["attendance"] < 75:
    tips.append("Improve class attendance.")
if values["study_hours"] < 10:
    tips.append("Schedule more weekly study time.")
if values["assignment_avg"] < 50:
    tips.append("Get support with assignments.")
if values["midterm"] < 50:
    tips.append("Revise weak topics before the final exam.")
for tip in tips or ["Keep up the current habits."]:
    st.write("-", tip)
