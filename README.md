# Mini Search Engine Indonesia

Aplikasi pencarian dokumen Information Retrieval untuk topik vaksinasi campak,
membandingkan **sistem klasik (TF-IDF)** dengan **sistem modern (SBERT + Cross-Encoder)**
di atas 50 dokumen yang sama.

## Cara Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

> Saat pertama kali membuka mode Modern atau tab Evaluasi, model SBERT dan
> cross-encoder diunduh dari HuggingFace (butuh koneksi internet). Setelah itu
> di-cache lokal.

## Dua Sistem

**Klasik (TF-IDF)**
1. **Preprocessing** — case folding, pembersihan tanda baca, normalisasi slang, stopword removal, Sastrawi stemming
2. **Indexing** — Inverted Index dan TF-IDF manual (log frequency weighting)
3. **Retrieval** — Vector Space Model dengan Cosine Similarity (sklearn TfidfVectorizer)

**Modern (Two-Stage Retrieval + Score Fusion)**
1. **Preprocessing** — sama seperti sistem klasik (`preprocess_text`: case folding, slang, stopword removal, Sastrawi stemming) diberikan ke bi-encoder, bukan preprocessing ringan — secara empiris terbukti lebih baik untuk model ini
2. **Retrieval (Bi-Encoder)** — `denaya/indoSBERT-large` meng-encode dokumen & query, Cosine Similarity meranking seluruh kandidat (setelah filter platform)
3. **Reranking + Fusion** — `madebyaris/rerank-indonesia` menskor kandidat, digabung dengan skor cosine bi-encoder (fusion, alpha=0.8) untuk ranking akhir Top-K (K diatur lewat slider)

## Antarmuka

- **Tab Pencarian** — filter pencarian di bagian atas: pilih sistem yang ditampilkan (Klasik, Modern, atau keduanya berdampingan untuk perbandingan langsung), slider Top-K, filter platform sumber (Twitter/X, Instagram, Facebook), slider skor minimum, dan toggle penyorotan kata kunci yang cocok pada teks dokumen.
- **Tab Evaluasi** — perbandingan MAP, MRR, Precision@5, Recall@5, F-Measure@5, NDCG@5, dan NDCG@10 atas 5 ground-truth query (relevansi bertingkat 0/1/2), tiga baris: Klasik (TF-IDF), ablasi Tahap 1 (IndoSBERT sebelum rerank), dan Modern hasil akhir (IndoSBERT + Cross-Encoder).

## Dataset

50 dokumen dari social media (Twitter/X, Instagram, Facebook) tentang vaksinasi campak. Platform diekstrak otomatis dari kolom `Sumber` (URL) untuk keperluan filter.
