import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
import pickle

df = pd.read_csv("data/trips_processed.csv")
X = df.drop("risk_level", axis=1)
y = df["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Train size:", len(X_train), "Test size:", len(X_test))

lr  = LogisticRegression(max_iter=500)
rf  = RandomForestClassifier(n_estimators=100, random_state=42)
xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric="mlogloss")

for name, model in [("LogisticRegression", lr), ("RandomForest", rf), ("XGBoost", xgb)]:
    cv = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    model.fit(X_train, y_train)
    acc = (model.predict(X_test) == y_test).mean()
    print(name + ": CV=" + str(round(cv.mean(),2)) + " Test=" + str(round(acc,2)))

print("=== XGBoost Report ===")
print(classification_report(y_test, xgb.predict(X_test), target_names=["High","Low","Medium"]))

pickle.dump(xgb, open("models/trips_model.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("models/feature_columns.pkl", "wb"))
print("Model saved!")
