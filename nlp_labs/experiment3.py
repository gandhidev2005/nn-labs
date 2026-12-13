"""Original experiment code, unchanged."""

CODE = r'''!pip install -q spacy
!python -m spacy download en_core_web_sm

import spacy

nlp = spacy.load("en_core_web_sm")

text = """Microsoft CEO Satya Nadella visited Seattle.
He announced a new AI project on 10 September 2025.
OpenAI and NVIDIA showcased new technologies.
Many researchers attended the conference.
The event focused on Artificial Intelligence.
Companies discussed cloud computing and machine learning."""

doc = nlp(text)

print("POS TAGGING")
for token in doc:
    print(token.text, "->", token.pos_, token.tag_)

print("\nNAMED ENTITY RECOGNITION")
for ent in doc.ents:
    print(ent.text, "->", ent.label_)
'''
