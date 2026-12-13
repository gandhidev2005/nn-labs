"""Access or run the original experiment codes."""

from importlib import import_module

EXPERIMENTS = {
    1: "Tokenization, stemming, lemmatization",
    2: "Unigram, bigram, trigram probabilities",
    3: "POS tagging and named entity recognition",
    4: "TF-IDF Naive Bayes sentiment classifier",
    5: "VADER sentiment analysis",
    6: "LSTM next-word prediction and generation",
    7: "BERT summarization and question answering",
    8: "LSTM next-word prediction with accuracy plot",
}


def _module(number):
    if number not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {number}. Use 1-8.")
    return import_module(f"nlp_labs.experiment{number}")


def list_experiments():
    return dict(EXPERIMENTS)


def get_code(number):
    """Return the original experiment code as written."""
    return _module(number).CODE


def print_code(number):
    """Print the original experiment code as written."""
    print(get_code(number), end="")
    return get_code(number)


def run_experiment(number):
    """Run the original experiment code.

    Notebook lines that start with ! are skipped, because they only work in Colab.
    """
    code = get_code(number)
    python_code = "\n".join(
        line for line in code.splitlines() if not line.lstrip().startswith("!")
    )
    exec(python_code, {"__name__": "__main__"})
