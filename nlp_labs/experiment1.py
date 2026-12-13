"""Original experiment code, unchanged."""

CODE = r'''import nltk
import string

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

text = """Students are learning Artificial Intelligence.
They are studying Natural Language Processing.
Machines understand human languages using NLP.
Tokenization divides text into smaller words.
Stemming reduces words to their root form.
Lemmatization converts words into meaningful base forms."""

print("Sentences:", sent_tokenize(text))

words = word_tokenize(text)
print("Words:", words)

words = [w for w in words if w not in string.punctuation]
print("After Punctuation Removal:", words)

words = [w for w in words if w.lower() not in stopwords.words('english')]
print("After Stopword Removal:", words)

stemmer = PorterStemmer()
print("Stemming:", [stemmer.stem(w) for w in words])

lemma = WordNetLemmatizer()
print("Lemmatization:", [lemma.lemmatize(w) for w in words])
'''
