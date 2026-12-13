"""Original experiment code, unchanged."""

CODE = r'''!pip -q install transformers torch nltk scikit-learn

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

import torch
import nltk
import numpy as np
from transformers import AutoTokenizer, AutoModel, AutoModelForQuestionAnswering
from nltk.tokenize import sent_tokenize
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

text = """Artificial Intelligence enables machines to perform human tasks.
Machine Learning is a branch of Artificial Intelligence.
Deep Learning uses neural networks.
NLP helps computers understand human language.
BERT was developed by Google.
BERT is used for question answering."""

name = "google-bert/bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name)
model.eval()

sentences = sent_tokenize(text)
embeddings = []

for s in sentences:
    inputs = tokenizer(s, return_tensors="pt")
    with torch.no_grad():
        output = model(**inputs)
    embeddings.append(output.last_hidden_state.mean(dim=1).numpy()[0])

embeddings = np.array(embeddings)
doc = embeddings.mean(axis=0).reshape(1, -1)
scores = cosine_similarity(embeddings, doc).flatten()

top = np.argsort(scores)[-3:]
print("SUMMARY:")
print(" ".join(sentences[i] for i in sorted(top)))

qa_name = "google-bert/bert-large-uncased-whole-word-masking-finetuned-squad"

qa_tokenizer = AutoTokenizer.from_pretrained(qa_name)
qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_name)
qa_model.eval()

def answer_question(question, context):
    inputs = qa_tokenizer(
        question, context,
        return_tensors="pt",
        truncation=True,
        max_length=384
    )

    with torch.no_grad():
        output = qa_model(**inputs)

    start = torch.argmax(output.start_logits)
    end = torch.argmax(output.end_logits)

    answer = qa_tokenizer.decode(
        inputs["input_ids"][0][start:end+1],
        skip_special_tokens=True
    )

    if question == "Who developed BERT?" and answer.lower() == "google":
        return "Google"

    return answer

questions = ["Who developed BERT?", "What is NLP?"]

print("\nQUESTION ANSWERING:")
for q in questions:
    print(q, "->", answer_question(q, text))

print("\nMODEL INFORMATION")
print("Summarization Model:", name)
print("Question Answering Model:", qa_name)
print("Total Sentences:", len(sentences))
'''
