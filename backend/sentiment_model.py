
import os
import re
import unicodedata
import joblib

from scipy.sparse import hstack


# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SENTIMENT_DIR = os.path.join(
    BASE_DIR, "models", "sentiment"
)

WORD_PATH = os.path.join(
    SENTIMENT_DIR, "word_vectorizer.pkl"
)

CHAR_PATH = os.path.join(
    SENTIMENT_DIR, "char_vectorizer.pkl"
)

MODEL_PATH = os.path.join(
    SENTIMENT_DIR, "class_weighted_logistic_regression.pkl"
)


# Exact preprocessing from the original TF-IDF training notebook
def clean_text(text):
    text = str(text)

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove emojis
    text = re.sub(
        r"[\U0001F000-\U0001FAFF"
        r"\U00002700-\U000027BF"
        r"\U00002600-\U000026FF"
        r"\U0001F1E0-\U0001F1FF]+",
        "",
        text
    )

    # Remove special characters and punctuation
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


class SentimentModel:

    def __init__(self):

        print("Loading Word TF-IDF vectorizer...")
        self.word_vectorizer = joblib.load(WORD_PATH)

        print("Loading Character TF-IDF vectorizer...")
        self.char_vectorizer = joblib.load(CHAR_PATH)

        print("Loading trained Logistic Regression model...")
        self.model = joblib.load(MODEL_PATH)

        self.id2label = {
            0: "Negative",
            1: "Neutral",
            2: "Positive"
        }

        # Verify compatibility of saved artifacts
        expected_features = (
            self.word_vectorizer.transform(["test"]).shape[1]
            + self.char_vectorizer.transform(["test"]).shape[1]
        )

        if self.model.n_features_in_ != expected_features:
            raise ValueError(
                "Feature mismatch between saved vectorizers "
                "and Logistic Regression model."
            )

        print("Sentiment model loaded successfully!")

    def predict(self, text):

        cleaned_text = clean_text(text)

        if not cleaned_text:
            raise ValueError(
                "Please enter a valid sentence."
            )

        # Transform using the original saved vectorizers
        X_word = self.word_vectorizer.transform(
            [cleaned_text]
        )

        X_char = self.char_vectorizer.transform(
            [cleaned_text]
        )

        # Original feature combination order: word, then character
        X_combined = hstack(
            [X_word, X_char]
        ).tocsr()

        # Predict using the existing trained classifier
        predicted_class = int(
            self.model.predict(X_combined)[0]
        )

        probabilities = self.model.predict_proba(
            X_combined
        )[0]

        class_index = list(self.model.classes_).index(
            predicted_class
        )

        confidence = float(
            probabilities[class_index]
        )

        return {
            "sentiment": self.id2label[predicted_class],
            "confidence": round(confidence, 4),
            "cleaned_text": cleaned_text
        }


# Load the trained artifacts once when the backend starts
sentiment_model = SentimentModel()
