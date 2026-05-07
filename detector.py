import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline

# -----------------------------
# SAMPLE DATASET
# -----------------------------
data = {
    "email": [
        "Your account has been suspended. Click here to verify.",
        "Congratulations! You won a free iPhone. Visit http://fake.com",
        "Meeting scheduled tomorrow at 10 AM.",
        "Please review the attached project report.",
        "Update your bank password immediately.",
        "Limited offer! Claim your reward now.",
        "Lunch at 1 PM?",
        "Project submission deadline extended."
    ],
    "label": [
        "Phishing",
        "Phishing",
        "Safe",
        "Safe",
        "Phishing",
        "Phishing",
        "Safe",
        "Safe"
    ]
}

df = pd.DataFrame(data)

# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "URL", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

df["email"] = df["email"].apply(clean_text)

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["email"],
    df["label"],
    test_size=0.3,
    random_state=42
)

# -----------------------------
# MACHINE LEARNING PIPELINE
# -----------------------------
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# -----------------------------
# RESULTS
# -----------------------------
accuracy = accuracy_score(y_test, predictions)
cm = confusion_matrix(y_test, predictions)

print("\n✅ Model Accuracy:", round(accuracy * 100, 2), "%")

print("\n📊 Confusion Matrix:")
print(cm)

# -----------------------------
# USER INPUT
# -----------------------------
print("\n============================")
email = input("Enter email text: ")

email = clean_text(email)

result = model.predict([email])[0]

print("\n🔍 Prediction:", result)

if result == "Phishing":
    print("⚠ Warning: This email may be dangerous.")
else:
    print("✅ This email appears safe.")