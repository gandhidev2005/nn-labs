"""Original experiment code, unchanged."""

CODE = r'''!pip install -q tensorflow numpy

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

text = """Natural language processing helps computers understand language.
Machine learning is part of artificial intelligence.
Deep learning is used in natural language processing.
LSTM networks are useful for sequence modeling.
LSTM networks remember previous words.
Natural language processing is used for text generation."""

tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])

total_words = len(tokenizer.word_index) + 1

sequences = []

for line in text.split("\n"):
    tokens = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(tokens)):
        sequences.append(tokens[:i+1])

max_len = max(len(x) for x in sequences)

sequences = pad_sequences(sequences, maxlen=max_len, padding="pre")

X = sequences[:, :-1]
y = tf.keras.utils.to_categorical(sequences[:, -1], num_classes=total_words)

model = Sequential([
    Embedding(total_words, 50),
    LSTM(64),
    Dense(total_words, activation="softmax")
])

model.compile(loss="categorical_crossentropy",
              optimizer="adam", metrics=["accuracy"])

model.fit(X, y, epochs=50, verbose=1)

def predict_next_word(sentence):
    tokens = tokenizer.texts_to_sequences([sentence])[0]
    tokens = pad_sequences([tokens], maxlen=max_len-1, padding="pre")
    prediction = model.predict(tokens, verbose=0)
    index = np.argmax(prediction)

    for word, i in tokenizer.word_index.items():
        if i == index:
            return word

    return ""

test = ["natural language", "machine learning",
        "deep learning", "LSTM networks"]

for sentence in test:
    print(sentence, "->", predict_next_word(sentence))

seed = "natural language processing"

for i in range(5):
    word = predict_next_word(seed)
    seed += " " + word

print("\nGenerated Text:", seed)
'''
