# train.py

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


def split_data(df, target='Accident_Severity'):
    X = df.drop(target, axis=1)
    y = df[target]

    return train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


def balance_data(X_train, y_train):
    sm = SMOTE(random_state=42)
    return sm.fit_resample(X_train, y_train)


def train_models(X_train, y_train):
    lr = LogisticRegression(max_iter=500)
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    xgb = XGBClassifier(
        max_depth=6,
        learning_rate=0.1,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        objective='multi:softmax'
    )

    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)
    xgb.fit(X_train, y_train)

    return lr, rf, xgb


def save_models(lr, rf, xgb):
    joblib.dump(lr, "models/logistic_regression.pkl")
    joblib.dump(rf, "models/random_forest.pkl")
    joblib.dump(xgb, "models/xgboost.pkl")


def evaluate(model, X_test, y_test, name):
    pred = model.predict(X_test)

    print(f"----- {name} -----")
    print("Accuracy:", accuracy_score(y_test, pred))
    print("F1 Score:", f1_score(y_test, pred, average="macro"))
    print("\nClassification Report:\n", classification_report(y_test, pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, pred))
    print("\n")
