"""Original experiment code, unchanged."""

CODE = r'''from nltk.util import ngrams
from collections import Counter

corpus = """The cat sat on the mat.
The dog sat on the rug.
The cat chased the mouse.
The dog chased the cat.
Cats and dogs are friendly animals.
The cat likes milk."""

words = corpus.lower().replace(".", "").split()

uni = Counter(words)
total = len(words)

print("Unigram Probabilities:")
for w, c in uni.items():
    print(w, "=", round(c/total, 3))

bi = Counter(ngrams(words, 2))

print("\nBigram Probabilities:")
for (w1, w2), c in bi.items():
    print(w1, w2, "=", round(c/uni[w1], 3))

tri = Counter(ngrams(words, 3))

print("\nTrigram Probabilities:")
for (w1, w2, w3), c in tri.items():
    context = sum(v for (a, b, d), v in tri.items()
                  if a == w1 and b == w2)
    print(w1, w2, w3, "=", round(c/context, 3))

print("\nPredictions:")

print("Unigram:", uni.most_common(1)[0][0])

print("Bigram (the):",
      max((w2 for w1, w2 in bi if w1 == "the"),
          key=lambda x: bi[("the", x)]))

print("Trigram (the cat):",
      max((w3 for w1, w2, w3 in tri if w1 == "the" and w2 == "cat"),
          key=lambda x: tri[("the", "cat", x)]))
'''
