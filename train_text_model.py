import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

df = pd.read_csv("text_stress_dataset.csv")  

vectorizer = TfidfVectorizer(max_features=500)
X = vectorizer.fit_transform(df["text"])
y = df["label"]

clf = LogisticRegression()
clf.fit(X, y)

with open("text_model.pkl", "wb") as f:
    pickle.dump((vectorizer, clf), f)
