"""Original experiment code, unchanged."""

CODE = r'''!pip install -q nltk pandas seaborn

import nltk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.sentiment import SentimentIntensityAnalyzer

nltk.download("vader_lexicon", quiet=True)

sia = SentimentIntensityAnalyzer()

texts = [
    "I love this movie. It is amazing.",
    "The product is excellent and wonderful.",
    "The service was friendly and helpful.",
    "I hate this movie. It was terrible.",
    "The product quality is poor and disappointing."
]

results = []

for text in texts:
    score = sia.polarity_scores(text)
    c = score["compound"]

    if c > 0:
        sentiment = "Positive"
    elif c < 0:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    results.append([text, c, sentiment])

df = pd.DataFrame(results, columns=["Text", "Compound", "Sentiment"])

print("SENTIMENT RESULTS")
print(df.to_string(index=False))

print("\nSENTIMENT SUMMARY")
print(df["Sentiment"].value_counts())

sns.countplot(data=df, x="Sentiment", hue="Sentiment",
              palette="Set2", legend=False)

plt.title("Sentiment Distribution")
plt.show()

new_text = "I really enjoyed this excellent product."

score = sia.polarity_scores(new_text)
c = score["compound"]

if c > 0:
    result = "Positive"
elif c < 0:
    result = "Negative"
else:
    result = "Neutral"

print("\nNew Sentence:", new_text)
print("Score:", c)
print("Sentiment:", result)
'''
