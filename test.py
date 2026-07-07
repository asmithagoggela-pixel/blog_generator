import joblib

# Load model
model = joblib.load("./model.pkl")
vectorizer = joblib.load("./vectorizer.pkl")

# Input message
msg = input("Enter a message: ")

# Predict
vec = vectorizer.transform([msg])
result = model.predict(vec)

print("Spam" if result[0] == "spam" else "Not Spam")