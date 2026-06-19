import pandas as pd

# Load dataset
df = pd.read_csv('IMDB Dataset.csv')

# Explore
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nColumn names:", df.columns.tolist())
print("\nSentiment Counts:")
print(df['sentiment'].value_counts())
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords')

# Initialize
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Remove special characters
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    # Lowercase
    text = text.lower()
    # Split into words
    words = text.split()
    # Remove stopwords and stem
    words = [ps.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

# Apply cleaning
df['review'] = df['review'].apply(clean_text)

print("✅ Text Cleaning Done!")
print("\nCleaned sample:")
print(df['review'][0])

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Convert labels to numbers
df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# Separate features and label
X = df['review']
y = df['sentiment']

# Split data - 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert text to numbers using TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("✅ TF-IDF Done!")
print("Training size:", X_train_tfidf.shape)
print("Testing size:", X_test_tfidf.shape)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("✅ Model Training Done!")

# Test the model
y_pred = model.predict(X_test_tfidf)

# Evaluate
print("\n📊 Accuracy:", accuracy_score(y_test, y_pred))
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))
print("\n🔢 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Function to predict sentiment
def predict_sentiment(review):
    cleaned = clean_text(review)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)
    if prediction[0] == 1:
        return "🟢 POSITIVE"
    else:
        return "🔴 NEGATIVE"

# Test with sample reviews
review1 = "This movie was absolutely fantastic! Great acting and amazing storyline."
review2 = "Terrible movie, waste of time. Bad acting and boring plot."

print("\n--- Testing Our Model ---")
print("\nReview 1:", predict_sentiment(review1))
print("\nReview 2:", predict_sentiment(review2))