import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# 1. Sample dataset of Indian UPI / Card transaction descriptions
data = [
    ("UPI-SWIGGY-BANGALORE", "Food & Dining"),
    ("ZOMATO ONLINE ORDER", "Food & Dining"),
    ("STARBUCKS COFFEE INDIA", "Food & Dining"),
    ("BLINKIT GROCERY DELIVERY", "Groceries"),
    ("BIGBASKET DAILY", "Groceries"),
    ("DMART RETAIL STORE", "Groceries"),
    ("UBER INDIA SYSTEMS", "Transport"),
    ("OLA CABS RIDE", "Transport"),
    ("INDIAN RAILWAYS IRCTC", "Transport"),
    ("SHELL PETROL PUMP", "Transport"),
    ("NETFLIX SUBSCRIPTION", "Entertainment"),
    ("BOOKMYSHOW TICKETS", "Entertainment"),
    ("SPOTIFY PREMIUM", "Entertainment"),
    ("AMAZON SELLER SERVICES", "Shopping"),
    ("FLIPKART INTERNET PVT", "Shopping"),
    ("MYNTRA DESIGNS", "Shopping"),
    ("BESCOM ELECTRICITY BILL", "Utilities"),
    ("AIRTEL POSTPAID BILL", "Utilities"),
    ("JIO FIBER RECHARGE", "Utilities"),
    ("APOLLO PHARMACY", "Healthcare"),
    ("PRACTO CONSULTATION", "Healthcare"),
    ("1MG TECHNOLOGIES", "Healthcare")
]

# Multiply data slightly for clean train/test demonstration
df = pd.DataFrame(data * 5, columns=["description", "category"])

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["description"], df["category"], test_size=0.2, random_state=42
)

# 3. Build NLP + ML Pipeline
model_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000))
])

# 4. Train and Evaluate
model_pipeline.fit(X_train, y_train)
predictions = model_pipeline.predict(X_test)
print("Model Evaluation:\n", classification_report(y_test, predictions))

# 5. Save the trained pipeline
joblib.dump(model_pipeline, "expense_classifier.pkl")
print("Model saved successfully as expense_classifier.pkl")