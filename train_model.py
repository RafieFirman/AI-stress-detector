import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os

DATA_PATH = "stress_level.csv"
TARGET_COL = "StressLevel"  

def load_data(path):
    df = pd.read_csv(path)
    return df

def normalize_column_names(df):
    rename_map = {
        "Durasi tidur": "SleepDuration",
        "Kualitas tidur": "QualityOfSleep",
        "Aktivitas Fisik": "PhysicalActivity",
        "Rata-rata detak jantung": "HeartRate",
        "Jumlah langkah kaki harian": "DailySteps",
        "Usia": "Age",
        "Pekerjaan": "Occupation",
        "Gender": "Gender",
        "BMI": "BMI",
        "Gangguan tidur": "Disorder",
        "FreeText": "text",
        "free_text": "text",
    }
    for k,v in rename_map.items():
        if k in df.columns and v not in df.columns:
            df = df.rename(columns={k:v})
    return df

def train_pipeline(df):
    df = normalize_column_names(df)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in data. Available columns: {df.columns.tolist()}")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preproc = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ], sparse_threshold=0)

    pipe = Pipeline([
        ("preproc", preproc),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_val)
    print("Accuracy (val):", accuracy_score(y_val, y_pred))
    print("Classification report:")
    print(classification_report(y_val, y_pred))

    with open("model.pkl", "wb") as f:
        pickle.dump(pipe, f)
    print("Saved model.pkl")

    meta = {"num_cols": num_cols, "cat_cols": cat_cols}
    with open("model_meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    return pipe

def train_text_model(df):
    text_col = None
    for candidate in ["text", "FreeText", "free_text"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if not text_col:
        print("No text column found. Skipping text model training.")
        return None

    if "text_label" not in df.columns:
        print("Text column found but 'text_label' not in data. Skipping text model training.")
        return None

    td = df[[text_col, "text_label"]].dropna()
    vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1,2))
    X = vectorizer.fit_transform(td[text_col].astype(str))
    y = td["text_label"]
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    with open("text_model.pkl", "wb") as f:
        pickle.dump((vectorizer, clf), f)
    print("Saved text_model.pkl")
    return (vectorizer, clf)

if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"{DATA_PATH} not found. Place your CSV in the working dir.")

    df = load_data(DATA_PATH)
    pipe = train_pipeline(df)
    train_text_model(df)
