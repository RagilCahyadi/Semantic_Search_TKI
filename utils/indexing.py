import math
from collections import defaultdict


def create_inverted_index(processed_texts: dict) -> dict:
    """
    processed_texts: {doc_id: processed_text_string}
    Returns: {term: {doc_id: tf_count}}
    """
    inverted_index = defaultdict(dict)
    for doc_id, text in processed_texts.items():
        tokens = str(text).split()
        for token in tokens:
            inverted_index[token][doc_id] = inverted_index[token].get(doc_id, 0) + 1
    return dict(inverted_index)


def compute_idf(df_t: int, N: int) -> float:
    """IDF(t) = log10(N / df_t) + 1."""
    return math.log10(N / df_t) + 1
