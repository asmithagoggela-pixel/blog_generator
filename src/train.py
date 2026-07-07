import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from preprocess import clean_text

# Load dataset
df = pd.read_csv("./dataset/spam.csv", encoding='latin-1')

# Clean text
df["clean"] = df["message"].apply(clean_text)

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)

# Save model
joblib.dump(model, "./model.pkl")
joblib.dump(vectorizer, "./vectorizer.pkl")

print("Model trained and saved!")