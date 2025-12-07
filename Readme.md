Road Accident Severity Prediction 🚦

Predict the severity of UK road accidents using machine learning. This project includes data preprocessing, feature engineering, encoding, balancing, model training, and evaluation.

Dataset

Source: Kaggle — UK_Accident.csv

Rows: ~1,504,150

Columns: 33 (before preprocessing)

Processed CSV: 28 columns after cleaning and feature engineering

Features & Preprocessing

Dropped irrelevant or high-cardinality columns

Filled missing values with mode

Feature engineering:

Extracted hour from Time

Created Is_Weekend flag

Created Is_Day flag from Light_Conditions

Encoded categorical variables using LabelEncoder

Models

Logistic Regression

Random Forest Classifier

XGBoost Classifier

Dataset balancing using SMOTE

Evaluation metrics: Accuracy, F1 score, classification report, confusion matrix

Folder Structure
Road-accident-severity-ml/
├── data/
│   ├── raw/UK_Accident.csv
│   └── processed/accident_processed.csv
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── xgboost.pkl
├── notebooks/accident_severity.ipynb
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── utils.py
└── README.md

Usage

Preprocess data:

from preprocess import load_data, clean_data, feature_engineering, encode_data, save_processed

df = load_data("data/raw/UK_Accident.csv")
df = clean_data(df)
df = feature_engineering(df)
df = encode_data(df)
save_processed(df)


Train and evaluate models:

from train import split_data, balance_data, train_models, evaluate, save_models

X_train, X_test, y_train, y_test = split_data(df)
X_train, y_train = balance_data(X_train, y_train)

lr, rf, xgb = train_models(X_train, y_train)

evaluate(lr, X_test, y_test, "Logistic Regression")
evaluate(rf, X_test, y_test, "Random Forest")
evaluate(xgb, X_test, y_test, "XGBoost")

save_models(lr, rf, xgb)

Output

Processed CSV: data/processed/accident_processed.csv

Trained Models: .pkl files in models/

Requirements
pip install pandas scikit-learn xgboost imbalanced-learn joblib

License

Dataset licensed via Kaggle. Code provided for educational purposes.