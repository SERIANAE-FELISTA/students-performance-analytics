# Student Performance Analytics System

A machine learning project that predicts whether a student is likely to pass.

## What it does

- Predicts pass or fail from attendance, study hours, assignment average and midterm score
- Compares Logistic Regression with Random Forest and keeps the better model
- Shows the pass rate and averages in a dashboard
- Recommends ways a student can improve

## Tools

Python, pandas, NumPy, scikit-learn, Streamlit

## Project files

- `train.py`: creates the data and trains the model
- `app.py`: the dashboard

## How to run

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```
