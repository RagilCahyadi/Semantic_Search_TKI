def load_cross_encoder(model_name: str = "madebyaris/rerank-indonesia"):
    """Load pre-trained cross-encoder reranker. Diunduh dari HuggingFace saat pertama kali."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


def rerank(query: str, candidate_ids: list, doc_texts: list, model,
           top_k: int = 5) -> list:
    """
    Rerank kandidat memakai cross-encoder.
    - query: teks query asli (tanpa preprocessing agresif)
    - candidate_ids: list doc_id hasil tahap retrieval
    - doc_texts: seluruh teks dokumen (list, diindeks oleh doc_id)
    Return list (doc_id, score) terurut menurun, dibatasi top_k.
    """
    if not candidate_ids:
        return []
    pairs = [(query, doc_texts[doc_id]) for doc_id in candidate_ids]
    scores = model.predict(pairs)
    scored = list(zip(candidate_ids, (float(s) for s in scores)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def _minmax_normalize(values: list) -> list:
    """Scale values to [0, 1]. If all values are equal, return 0.5 for each (no signal)."""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def fuse_rerank_with_details(query: str, candidates: list, doc_texts: list, model,
                             alpha: float = 0.8, top_k: int = 5) -> list:
    """
    Sama seperti fuse_rerank, tapi mengembalikan rincian skor tiap tahap
    (untuk menampilkan rumus fusion lengkap per rank di UI).
    Return list of dict {doc_id, raw_cosine, raw_ce, norm_cosine, norm_ce,
    fused_score}, terurut menurun berdasarkan fused_score, dibatasi top_k.
    """
    if not candidates:
        return []
    candidate_ids = [doc_id for doc_id, _ in candidates]
    cosine_scores = [score for _, score in candidates]
    pairs = [(query, doc_texts[doc_id]) for doc_id in candidate_ids]
    ce_scores = [float(s) for s in model.predict(pairs)]

    norm_cosine = _minmax_normalize(cosine_scores)
    norm_ce = _minmax_normalize(ce_scores)
    fused = [alpha * ce + (1 - alpha) * cos for ce, cos in zip(norm_ce, norm_cosine)]

    rows = [
        {
            "doc_id": doc_id,
            "raw_cosine": raw_cos,
            "raw_ce": raw_ce,
            "norm_cosine": n_cos,
            "norm_ce": n_ce,
            "fused_score": fused_score,
        }
        for doc_id, raw_cos, raw_ce, n_cos, n_ce, fused_score in zip(
            candidate_ids, cosine_scores, ce_scores, norm_cosine, norm_ce, fused
        )
    ]
    rows.sort(key=lambda r: r["fused_score"], reverse=True)
    return rows[:top_k]


def fuse_rerank(query: str, candidates: list, doc_texts: list, model,
                alpha: float = 0.8, top_k: int = 5) -> list:
    """
    Gabungkan skor cosine bi-encoder (retrieval) dengan skor cross-encoder (rerank)
    untuk ranking akhir, alih-alih memakai skor cross-encoder murni.
    - candidates: list (doc_id, cosine_score) dari tahap retrieval bi-encoder
    - alpha: bobot cross-encoder, 0.8 default (80% cross-encoder, 20% cosine bi-encoder)
    Return list (doc_id, fused_score) terurut menurun, dibatasi top_k.
    """
    rows = fuse_rerank_with_details(query, candidates, doc_texts, model, alpha, top_k)
    return [(row["doc_id"], row["fused_score"]) for row in rows]
