"""Generate synthetic student data, train a model, save data and model."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FEATURES = ["attendance", "study_hours", "assignment_avg", "midterm"]

rng = np.random.default_rng(42)
n = 1000
df = pd.DataFrame({
    "attendance": rng.uniform(40, 100, n).round(1),
    "study_hours": rng.uniform(0, 30, n).round(1),
    "assignment_avg": rng.normal(65, 15, n).clip(0, 100).round(1),
    "midterm": rng.normal(60, 17, n).clip(0, 100).round(1),
})
score = (0.2 * df.attendance + 0.6 * df.study_hours + 0.25 * df.assignment_avg
         + 0.35 * df.midterm + rng.normal(0, 6, n))
df["passed"] = (score > 62).astype(int)
df.to_csv("students.csv", index=False)

X_train, X_test, y_train, y_test = train_test_split(
    df[FEATURES], df.passed, test_size=0.2, random_state=42, stratify=df.passed)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}
best, best_f1 = None, 0
for name, model in models.items():
    pred = model.fit(X_train, y_train).predict(X_test)
    f1 = f1_score(y_test, pred)
    print(f"{name}: accuracy={accuracy_score(y_test, pred):.3f} f1={f1:.3f}")
    if f1 > best_f1:
        best, best_f1 = model, f1

joblib.dump(best, "model.joblib")
