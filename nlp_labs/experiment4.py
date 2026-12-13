"""Original experiment code, unchanged."""

CODE = r'''!pip install -q pandas seaborn scikit-learn

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

data = {
    "text": [
        "I love this product",
        "The movie was excellent",
        "The service was amazing",
        "I hate this product",
        "The movie was terrible",
        "The service was horrible",
        "The food was okay",
        "The movie was average",
        "The product is decent",
        "The service was normal"
    ],
    "sentiment": [
        "Positive", "Positive", "Positive",
        "Negative", "Negative", "Negative",
        "Neutral", "Neutral", "Neutral", "Neutral"
    ]
}

df = pd.DataFrame(data)

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df["text"])

model = MultinomialNB()
model.fit(X, df["sentiment"])

y_pred = model.predict(X)

print("Accuracy:", round(accuracy_score(df["sentiment"], y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(df["sentiment"], y_pred, zero_division=0))

labels = ["Positive", "Negative", "Neutral"]
cm = confusion_matrix(df["sentiment"], y_pred, labels=labels)

sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=labels, yticklabels=labels)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Sentiment Classification")
plt.show()

new_text = [
    "I love this amazing movie",
    "This product is terrible",
    "The service was okay"
]

pred = model.predict(tfidf.transform(new_text))

print("\nPredictions:")
for text, result in zip(new_text, pred):
    print(text, "->", result)
'''
