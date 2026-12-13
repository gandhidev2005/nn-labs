"""Original experiment code, unchanged."""

CODE = r'''!pip -q install tensorflow matplotlib

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

text = """Machine learning uses data.
Python is easy to learn.
Deep learning uses neural networks.
LSTM predicts next words.
Artificial intelligence is useful."""

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
total_words = len(tokenizer.word_index) + 1

sequences = []
for line in text.split("\n"):
    tokens = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(tokens)):
        sequences.append(tokens[:i+1])

max_len = max(len(s) for s in sequences)
sequences = pad_sequences(sequences, maxlen=max_len, padding="pre")

X = sequences[:, :-1]
y = tf.keras.utils.to_categorical(sequences[:, -1], num_classes=total_words)

model = Sequential([
    Embedding(total_words, 16),
    LSTM(32),
    Dense(total_words, activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
history = model.fit(X, y, epochs=30, verbose=1)

plt.plot(history.history["accuracy"])
plt.title("LSTM Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.show()

def predict_word(sentence):
    tokens = tokenizer.texts_to_sequences([sentence])[0]
    tokens = pad_sequences([tokens], maxlen=max_len-1, padding="pre")
    prediction = model.predict(tokens, verbose=0)
    index = np.argmax(prediction)
    for word, i in tokenizer.word_index.items():
        if i == index:
            return word
    return ""

tests = ["machine learning", "python is", "deep learning", "LSTM predicts"]

print("\nNext Word Prediction:")
for s in tests:
    print(s, "->", predict_word(s))

seed = "machine learning"
for _ in range(3):
    word = predict_word(seed)
    if not word:
        break
    seed += " " + word

print("\nGenerated Text:", seed)
'''
