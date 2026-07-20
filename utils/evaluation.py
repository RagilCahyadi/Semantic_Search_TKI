import math
from sklearn.metrics.pairwise import cosine_similarity

from utils.preprocessing import preprocess_text
from utils.semantic_retrieval import semantic_search
from utils.reranking import fuse_rerank


def compute_average_precision(ranked_doc_ids: list, relevance: dict) -> float:
    """AP untuk satu query. Dokumen relevan bila relevance > 0."""
    total_relevant = sum(1 for r in relevance.values() if r > 0)
    if total_relevant == 0:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for i, doc_id in enumerate(ranked_doc_ids, start=1):
        if relevance.get(doc_id, 0) > 0:
            hits += 1
            precision_sum += hits / i
    return precision_sum / total_relevant


def compute_mrr(all_rankings: list, all_relevance: list) -> float:
    """Mean Reciprocal Rank: 1/posisi dokumen relevan pertama, dirata-rata."""
    if not all_rankings:
        return 0.0
    rr_sum = 0.0
    for ranked, rel in zip(all_rankings, all_relevance):
        for i, doc_id in enumerate(ranked, start=1):
            if rel.get(doc_id, 0) > 0:
                rr_sum += 1.0 / i
                break
    return rr_sum / len(all_rankings)


def compute_precision(ranked_doc_ids: list, relevance: dict) -> float:
    """Precision = TP / (TP+FP) atas ranked_doc_ids yang diberikan (mis. Top-5)."""
    if not ranked_doc_ids:
        return 0.0
    tp = sum(1 for doc_id in ranked_doc_ids if relevance.get(doc_id, 0) > 0)
    return tp / len(ranked_doc_ids)


def compute_recall(ranked_doc_ids: list, relevance: dict) -> float:
    """Recall = TP / (TP+FN) atas total dokumen relevan di ground truth."""
    total_relevant = sum(1 for r in relevance.values() if r > 0)
    if total_relevant == 0:
        return 0.0
    tp = sum(1 for doc_id in ranked_doc_ids if relevance.get(doc_id, 0) > 0)
    return tp / total_relevant


def compute_f_measure(precision: float, recall: float) -> float:
    """F-Measure = 2 x P x R / (P+R), rata-rata harmonik precision & recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_ndcg(ranked_doc_ids: list, relevance: dict, k: int = 5) -> float:
    """NDCG@k memakai graded relevance. DCG = sum(rel_i / log2(i+1))."""
    dcg = 0.0
    for i, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = relevance.get(doc_id, 0)
        dcg += rel / math.log2(i + 1)
    ideal_rels = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(rel / math.log2(i + 1) for i, rel in enumerate(ideal_rels, start=1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


# Ground truth: doc_id = index DataFrame 0-49 (data.csv "No" - 1).
# Relevance graded: 2 = sangat relevan/substantif, 1 = relevan sebagian, 0 = tidak (default).
# Query natural-language, diparafrase agar TIDAK menyalin kosakata literal dari dokumen
# (menghindari bias TF-IDF yang menang otomatis pada kecocokan leksikal persis) — ini
# menguji kemampuan pemahaman semantik yang sesungguhnya, sesuai kondisi pengguna nyata.
#
# Dari 5 query: 3 query in-domain (relevan dengan dokumen di korpus — topik vaksin
# campak) dan 2 query out-of-domain (sengaja TIDAK ada dokumen relevan di korpus —
# menanyakan vaksin/penyakit lain yang tidak dibahas). Query out-of-domain menguji
# apakah sistem jujur mengembalikan skor rendah / tidak relevan, alih-alih memaksakan
# dokumen bertopik dekat (mis. "vaksin") seolah-olah menjawab pertanyaan — false
# positive check, bukan hanya mengukur recall pada query yang pasti terjawab.
GROUND_TRUTH = {
    "Apakah orang yang sudah berusia matang boleh mendapatkan suntikan pencegah penyakit campak?": {
        0: 2, 2: 2, 3: 2, 9: 2, 31: 2, 42: 2, 44: 2, 46: 2, 49: 2,
        1: 1,
    },
    "Dimana dan bagaimana caranya membawa buah hati untuk mendapatkan perlindungan dari penyakit campak, termasuk soal biayanya?": {
        16: 2, 21: 2, 26: 2, 28: 2, 32: 2, 33: 2, 40: 2, 41: 2,
        4: 1, 38: 1,
    },
    "Apakah petugas medis yang menangani pasien campak perlu memperbarui kekebalan tubuh mereka sendiri?": {
        8: 2, 9: 2, 13: 2,
        47: 1,
    },
    # Out-of-domain: prosedur vaksin DPT (difteri/tetanus/pertusis) — tidak dibahas
    # di korpus (korpus fokus pada vaksin campak), sehingga tidak ada dokumen relevan.
    "Bagaimana prosedur dan jadwal pemberian vaksinasi DPT (difteri, tetanus, pertusis) yang direkomendasikan untuk bayi di Indonesia, termasuk kapan waktu booster-nya diberikan?": {},
    # Out-of-domain: penanganan diare akibat rotavirus — juga tidak dibahas di korpus.
    "Apa langkah pencegahan dan penanganan yang tepat ketika balita mengalami diare berat akibat infeksi rotavirus?": {},
}


def rank_classic(query, vectorizer, tfidf_matrix, slang_dict, top_k: int = 5) -> list:
    """Ranking sistem klasik TF-IDF sebagai list doc_id (0-based), Top-k."""
    query_clean = preprocess_text(query, slang_dict)
    if not query_clean.strip():
        return []
    query_vec = vectorizer.transform([query_clean])
    scores = cosine_similarity(query_vec, tfidf_matrix)[0]
    ranked = scores.argsort()[::-1][:top_k]
    return [int(i) for i in ranked]


def rank_modern(query, bi_encoder, doc_embeddings, cross_encoder, doc_texts,
                slang_dict, top_k: int = 5) -> list:
    """Ranking sistem modern: bi-encoder retrieval (Top-10) + score fusion
    (alpha=0.8) dengan cross-encoder sebagai ranking akhir."""
    candidates = semantic_search(query, bi_encoder, doc_embeddings, slang_dict, top_k=10)
    fused = fuse_rerank(query, candidates, doc_texts, cross_encoder, alpha=0.8, top_k=top_k)
    return [doc_id for doc_id, _ in fused]


def rank_stage1_only(query, bi_encoder, doc_embeddings, slang_dict, top_k: int = 5) -> list:
    """Ranking Tahap 1 saja: bi-encoder retrieval murni (cosine), tanpa cross-encoder/fusion.
    Dipakai untuk ablasi internal Sistem B — mengisolasi kontribusi reranking (RQ2)."""
    candidates = semantic_search(query, bi_encoder, doc_embeddings, slang_dict, top_k=top_k)
    return [doc_id for doc_id, _ in candidates]


def evaluate_query(query: str, rank_fn, ground_truth: dict = GROUND_TRUTH) -> dict:
    """
    Hitung metrik IR (AP/RR/Precision@5/Recall@5/F-Measure@5/NDCG@5/NDCG@10)
    untuk SATU query saja (bukan rata-rata lintas query). rank_fn(query, top_k)
    -> list doc_id. Return None jika query tidak ada di ground_truth.
    """
    rel = ground_truth.get(query)
    if rel is None:
        return None
    r5 = rank_fn(query, 5)
    r10 = rank_fn(query, 10)
    precision_5 = compute_precision(r5, rel)
    recall_5 = compute_recall(r5, rel)
    return {
        "AP": compute_average_precision(r5, rel),
        "RR": compute_mrr([r5], [rel]),
        "Precision@5": precision_5,
        "Recall@5": recall_5,
        "F-Measure@5": compute_f_measure(precision_5, recall_5),
        "NDCG@5": compute_ndcg(r5, rel, k=5),
        "NDCG@10": compute_ndcg(r10, rel, k=10),
    }


def evaluate_system(rank_fn, ground_truth: dict = GROUND_TRUTH) -> tuple:
    """
    Jalankan rank_fn(query, top_k) -> list doc_id untuk tiap query di ground_truth,
    di cutoff Top-5 (MAP/MRR/NDCG@5) dan Top-10 (NDCG@10) secara terpisah.
    Return (aggregate: dict, per_query: list[dict]) — aggregate berisi rata-rata
    MAP/MRR/NDCG@5/NDCG@10; per_query berisi AP/RR/NDCG@5/NDCG@10 tiap query.
    """
    queries = list(ground_truth.keys())

    per_query = [
        {"Query": query, **evaluate_query(query, rank_fn, ground_truth)}
        for query in queries
    ]

    aggregate = {
        "MAP": sum(row["AP"] for row in per_query) / len(queries),
        "MRR": sum(row["RR"] for row in per_query) / len(queries),
        "Precision@5": sum(row["Precision@5"] for row in per_query) / len(queries),
        "Recall@5": sum(row["Recall@5"] for row in per_query) / len(queries),
        "F-Measure@5": sum(row["F-Measure@5"] for row in per_query) / len(queries),
        "NDCG@5": sum(row["NDCG@5"] for row in per_query) / len(queries),
        "NDCG@10": sum(row["NDCG@10"] for row in per_query) / len(queries),
    }
    return aggregate, per_query
