import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.preprocessing import preprocess_text


def load_bi_encoder(model_name: str = "denaya/indoSBERT-large"):
    """Load pre-trained SBERT bi-encoder. Diunduh dari HuggingFace saat pertama kali."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def encode_corpus(model, texts: list) -> np.ndarray:
    """Encode daftar teks jadi matrix embedding (n_docs, dim)."""
    return np.asarray(model.encode(list(texts)), dtype=float)


def rank_by_cosine(query_embedding: np.ndarray, doc_embeddings: np.ndarray,
                   top_k: int = 10) -> list:
    """Return list (doc_id, score) terurut cosine similarity menurun, dibatasi top_k."""
    query_2d = np.asarray(query_embedding, dtype=float).reshape(1, -1)
    scores = cosine_similarity(query_2d, np.asarray(doc_embeddings, dtype=float))[0]
    ranked_ids = scores.argsort()[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in ranked_ids]


def semantic_search(query: str, model, doc_embeddings: np.ndarray,
                    slang_dict: dict, top_k: int = 10) -> list:
    """Preprocess query -> encode -> cosine ranking. Return list (doc_id, score)."""
    query_clean = preprocess_text(query, slang_dict)
    query_embedding = np.asarray(model.encode([query_clean]), dtype=float)[0]
    return rank_by_cosine(query_embedding, doc_embeddings, top_k=top_k)
