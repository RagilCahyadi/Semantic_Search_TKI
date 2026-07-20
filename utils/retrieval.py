from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from utils.preprocessing import preprocess_text
from utils.indexing import compute_idf


def build_vectorizer(corpus: list):
    """
    corpus: list of processed text strings
    Returns: (vectorizer, tfidf_matrix)
    """
    vectorizer = TfidfVectorizer(sublinear_tf=True, norm=None)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return vectorizer, tfidf_matrix


def calculate_raw_dot_product(query_tfidf: dict, doc_tfidf: dict) -> float:
    """
    Calculate the raw dot product between query and document TF-IDF vectors.

    Args:
        query_tfidf: Dictionary of term -> TF-IDF score for query
        doc_tfidf: Dictionary of term -> TF-IDF score for document

    Returns:
        Float value of the dot product (sum of element-wise products)
    """
    return sum(
        query_tfidf.get(term, 0.0) * doc_tfidf.get(term, 0.0)
        for term in set(query_tfidf.keys()) | set(doc_tfidf.keys())
    )


def calculate_vector_magnitude(tfidf_dict: dict) -> float:
    """
    Calculate the magnitude (Euclidean norm) of a TF-IDF vector.

    Args:
        tfidf_dict: Dictionary of term -> TF-IDF score

    Returns:
        Float value of the vector magnitude (square root of sum of squares)
    """
    return (sum(score**2 for score in tfidf_dict.values())) ** 0.5


def search(
    query: str,
    vectorizer,
    tfidf_matrix,
    df,
    inverted_index: dict,
    slang_dict: dict,
    top_n: int = 5,
) -> list:
    """
    Returns list of result dicts sorted by cosine similarity descending.
    Each dict: {rank, score, original_text, processed_text, weighting_rows,
                raw_dot_product, query_magnitude, doc_magnitude}
    - weighting_rows: list of {Term, Tf, Df, N, Idf, Wdt} for term yang ada di query,
      sorted by Wdt descending (Idf = log10(N/Df)+1, Wdt = Tf x Idf)
    - raw_dot_product: dot product without normalization (over all terms in the
      sklearn TF-IDF vectors)
    - query_magnitude: Euclidean norm of query vector
    - doc_magnitude: Euclidean norm of document vector
    """
    query_clean = preprocess_text(query, slang_dict)
    query_terms = set(query_clean.split())
    if not query_terms:
        return []

    N_docs = len(df)
    query_vec = vectorizer.transform([query_clean])
    cosine_scores = cosine_similarity(query_vec, tfidf_matrix)[0]
    ranked_indices = cosine_scores.argsort()[::-1]

    # Extract query TF-IDF vector from vectorizer
    feature_names = vectorizer.get_feature_names_out()
    query_vec_dense = query_vec.toarray()[0]
    query_tfidf_all = {
        term: float(query_vec_dense[idx]) for idx, term in enumerate(feature_names)
    }
    query_magnitude = calculate_vector_magnitude(query_tfidf_all)

    results = []
    for doc_idx in ranked_indices:
        score = float(cosine_scores[doc_idx])
        if score <= 0:
            break
        if len(results) >= top_n:
            break

        doc_id = int(doc_idx)

        weighting_rows = []
        for term in query_terms:
            df_t = len(inverted_index.get(term, {}))
            tf = inverted_index.get(term, {}).get(doc_id, 0)
            if df_t == 0:
                idf, wdt = 0.0, 0.0
            else:
                idf = compute_idf(df_t, N_docs)
                wdt = tf * idf
            weighting_rows.append(
                {"Term": term, "Tf": tf, "Df": df_t, "N": N_docs, "Idf": idf, "Wdt": wdt}
            )
        weighting_rows.sort(key=lambda r: r["Wdt"], reverse=True)

        # Extract document TF-IDF vector from tfidf_matrix
        doc_vec_dense = tfidf_matrix[doc_idx].toarray()[0]
        doc_tfidf_all = {
            term: float(doc_vec_dense[idx]) for idx, term in enumerate(feature_names)
        }
        doc_magnitude = calculate_vector_magnitude(doc_tfidf_all)
        raw_dot_product = calculate_raw_dot_product(query_tfidf_all, doc_tfidf_all)

        results.append(
            {
                "rank": len(results) + 1,
                "doc_id": doc_id,
                "score": score,
                "original_text": df["Kalimat_Asli"].iloc[doc_idx],
                "processed_text": df["processed_text"].iloc[doc_idx],
                "weighting_rows": weighting_rows,
                "raw_dot_product": raw_dot_product,
                "query_magnitude": query_magnitude,
                "doc_magnitude": doc_magnitude,
            }
        )

    return results
