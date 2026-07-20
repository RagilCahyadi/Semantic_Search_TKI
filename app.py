import html
import re
import time

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA

from utils.data_loader import initialize_engine
from utils.retrieval import search
from utils.semantic_retrieval import load_bi_encoder, encode_corpus, semantic_search
from utils.preprocessing import preprocess_text
from utils.reranking import load_cross_encoder, fuse_rerank_with_details
from utils.evaluation import (
    GROUND_TRUTH, evaluate_query, evaluate_system, rank_classic, rank_modern,
    rank_stage1_only,
)

st.set_page_config(
    page_title="Mini Search Engine Indonesia", page_icon=":material/search:", layout="wide"
)

# --- Design layer -----------------------------------------------------------
# Dark-mode taste pass: warm-neutral near-black canvas (not cold slate-blue),
# single muted sage-green accent, flat fills (no gradients), near-invisible
# shadows, off-white/off-black text pairs — never pure #000/#fff. Plus Jakarta
# Sans for character. Applied via Streamlit theming (config.toml) + the scoped
# CSS below — NOT a React/Tailwind build, since Streamlit hosts the IR pipeline.
st.markdown(
    """
    <style>
            @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,400,0,0');
      @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
      :root {
                --accent: #4c9a6a;        /* muted sage green — solid fills */
                --accent-bright: #7fd99a; /* lighter mint-green — text, links, focus, badges */
                --accent-ink: #0f1a12;    /* near-black green — text sitting ON the accent fill */
                --surface: #201f1d;       /* cards / sidebar / inputs — lighter than the page */
                --surface-2: #292825;     /* raised surfaces, hover, expander panels */
                --ink: #f2f1ed;           /* warm off-white — headings, labels, short UI text */
                --body: #bdbab1;          /* warm light-gray — softer for long-form reading */
                --muted: #86837a;         /* dimmer warm gray — secondary text */
        --line: rgba(255,255,255,0.08);
        --radius: 14px;
        --shadow: 0 6px 16px -10px rgba(0,0,0,0.4);
      }

      /* Type: Plus Jakarta Sans everywhere except code/math (keep monospace) */
      html, body, .stApp, .stApp p, .stApp label, .stApp span, .stApp div,
      button, input, textarea, select {
        font-family: 'Plus Jakarta Sans', -apple-system, system-ui, sans-serif;
      }
      code, pre, kbd { font-family: ui-monospace, 'SFMono-Regular', monospace; }
      /* .katex intentionally excluded above: KaTeX positions fraction bars,
         numerators, and radicals using its own bundled font metrics. Forcing
         a generic monospace font onto it desyncs glyph boxes from the
         layout KaTeX computed, clipping tall elements like fraction numerators. */
            .material-symbols-rounded {
                font-family: 'Material Symbols Rounded';
                font-weight: normal;
                font-style: normal;
                font-size: inherit;
                line-height: 1;
                letter-spacing: normal;
                text-transform: none;
                display: inline-block;
                white-space: nowrap;
                word-wrap: normal;
                direction: ltr;
                -webkit-font-smoothing: antialiased;
                text-rendering: optimizeLegibility;
                font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24;
            }
      /* Icon spans lose to the broad ".stApp span" font rule above on plain
         specificity ("Material Symbols Rounded" name notwithstanding); this
         re-scopes with two selector components so icons win without !important.
         st.expander's icon= prop renders under its own testids (stExpanderIcon,
         plus stExpanderIconCheck/Error/Spinner for special icons), not stIconMaterial. */
      .stApp [data-testid="stIconMaterial"],
      .stApp [data-testid="stExpanderIcon"],
      .stApp [data-testid="stExpanderIconCheck"],
      .stApp [data-testid="stExpanderIconError"],
      .stApp [data-testid="stExpanderIconSpinner"],
      .stApp .material-symbols-rounded {
        font-family: 'Material Symbols Rounded';
      }

    /* Ambient depth: faint green glow so the dark bg isn't dead-flat */
      .stApp {
        background:
                    radial-gradient(1100px 520px at 82% -8%, rgba(76,154,106,0.07), transparent 60%),
                    radial-gradient(900px 480px at 8% 0%, rgba(76,154,106,0.04), transparent 55%);
      }

      .block-container { max-width: 1500px; padding-top: 2.2rem; padding-bottom: 4rem; }

      /* Long-form reading (result text, preprocessing output) gets a softer
         tone and roomier lines than headings/labels, so hierarchy stays clear
         without every paragraph reading at full-contrast black-on-white. */
      .stApp p { color: var(--body); line-height: 1.65; }

      /* Streamlit wraps button/tab labels in their own <p>, which the rule
         above would otherwise grey out (a directly-matched color always beats
         inheriting from the button/tab's own color) — let them inherit instead. */
      .stButton > button p, .stFormSubmitButton > button p, .stDownloadButton > button p,
      .stTabs [data-baseweb="tab"] p {
        color: inherit;
      }

      h1, h2, h3, h4 { letter-spacing: -0.02em; color: var(--ink); text-wrap: balance; }
      [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }

      /* Header block */
      .app-header { display: flex; align-items: center; gap: .85rem; margin-bottom: .2rem; }
      .app-mark {
        display: grid; place-items: center; width: 46px; height: 46px; flex: none;
        font-size: 1.75rem; color: var(--accent-bright);
      }
      .app-title { font-size: 2.05rem; font-weight: 800; line-height: 1.05; }
      .app-title .accent { color: var(--accent-bright); }
      .app-sub {
        color: var(--muted); font-size: 1rem; max-width: 65ch; line-height: 1.55;
        margin: .35rem 0 .1rem;
      }

      /* Buttons */
      .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        border-radius: 10px; border: 1px solid transparent; font-weight: 600;
        letter-spacing: .01em;
                background: var(--accent-bright);
                color: var(--accent-ink);
        transition: transform .16s ease, box-shadow .16s ease, filter .16s ease;
      }
      .stButton > button:hover, .stFormSubmitButton > button:hover,
      .stDownloadButton > button:hover {
        transform: translateY(-1px); filter: brightness(1.08);
        box-shadow: 0 10px 22px -10px rgba(76,154,106,0.35);
      }
      .stButton > button:active, .stFormSubmitButton > button:active {
        transform: scale(0.985);
      }

      /* Rank + score chips */
      .rank-badge {
                display: inline-block; color: var(--accent-ink); font-size: .72rem; font-weight: 800;
        letter-spacing: .05em; padding: 3px 10px; border-radius: 999px;
        vertical-align: middle;
        background: var(--accent-bright);
      }
      .score-label {
        display: inline-block; color: var(--muted); font-size: .82rem; font-weight: 600;
        margin-left: .45rem; vertical-align: middle;
        font-variant-numeric: tabular-nums;
      }

      /* Result cards */
      [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: var(--radius); border: 1px solid var(--line);
                background: var(--surface);
        box-shadow: var(--shadow);
        transition: border-color .2s ease, transform .2s ease, box-shadow .2s ease;
        animation: cardIn .38s cubic-bezier(.22,.61,.36,1) both;
      }
      [data-testid="stVerticalBlockBorderWrapper"]:hover {
                border-color: rgba(127,217,154,0.3); transform: translateY(-2px);
        box-shadow: 0 14px 30px -14px rgba(0,0,0,0.55);
      }
      @keyframes cardIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
      }

      /* Tabs — accent pill on the active tab */
      .stTabs [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--line); }
      .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0; padding: .35rem .9rem; color: var(--muted);
        font-weight: 600; transition: color .15s ease, background .15s ease;
      }
      .stTabs [data-baseweb="tab"]:hover { color: var(--ink); background: var(--surface); }
      .stTabs [aria-selected="true"] { color: var(--accent-bright) !important; }
      .stTabs [data-baseweb="tab-highlight"] { background: var(--accent-bright); height: 3px; }

      /* Inputs / selects */
      [data-testid="stTextInput"] input, [data-baseweb="select"] > div,
      [data-testid="stNumberInput"] input {
        border-radius: 10px !important;
      }
      [data-testid="stTextInput"] input:focus { border-color: var(--accent-bright) !important; }

      /* Sidebar */
      [data-testid="stSidebar"] {
                background: var(--surface);
        border-right: 1px solid var(--line);
      }
      [data-testid="stSidebar"] h3 {
        font-size: 1.02rem; text-transform: none; letter-spacing: -0.01em;
      }

      /* Expanders as soft panels — sit inside white cards, so use the
         slightly-tinted surface-2 to stay visible instead of blending in */
      [data-testid="stExpander"] {
        border: 1px solid var(--line); border-radius: 12px; background: var(--surface-2);
      }

      /* Accessible focus ring for keyboard nav */
      :focus-visible {
        outline: 2px solid var(--accent-bright); outline-offset: 2px; border-radius: 6px;
      }
      html { scroll-behavior: smooth; }

      /* Sidebar collapse arrow: Streamlit hides this until the sidebar header
         is hovered; keep it visible at rest so it doesn't read as missing. */
      [data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
            <div class="app-mark"><span class="material-symbols-rounded">search</span></div>
      <div>
        <div class="app-title">Mini Search Engine <span class="accent">Indonesia</span></div>
      </div>
    </div>
    <div class="app-sub">Pencarian dokumen vaksinasi campak — membandingkan sistem
    klasik (TF-IDF) dengan sistem modern (SBERT + Cross-Encoder).</div>
    """,
    unsafe_allow_html=True,
)

# --- Engine + cached model loaders ------------------------------------------
df, slang_dict, inverted_index, vectorizer, tfidf_matrix = (
    initialize_engine()
)
doc_texts = df["Kalimat_Asli"].tolist()


@st.cache_resource(show_spinner=False)
def load_bi_encoder_cached():
    """Load bi-encoder once (downloaded from HuggingFace first run)."""
    return load_bi_encoder()


@st.cache_resource(show_spinner=False)
def load_cross_encoder_cached():
    """Load cross-encoder once (downloaded from HuggingFace first run)."""
    return load_cross_encoder()


@st.cache_resource(show_spinner=False)
def build_doc_embeddings(_bi_encoder, texts_tuple, slang_items):
    """Encode the 50 documents once. _bi_encoder is prefixed so Streamlit skips hashing it."""
    slang = dict(slang_items)
    processed = [preprocess_text(t, slang) for t in texts_tuple]
    return encode_corpus(_bi_encoder, processed)


# Eager-load: SBERT bi-encoder + cross-encoder are loaded once at app startup
# (not on first Modern-mode interaction), so the download/load cost is paid
# upfront instead of surprising the user mid-search. A staged progress bar
# (rather than a single spinner) shows which step is running, since the first
# run downloads two HuggingFace models and can take a while.
_LOAD_STEPS = [
    ("Memuat Bi-Encoder (indoSBERT-large)...", 10),
    ("Memuat Cross-Encoder (reranker)...", 40),
    ("Meng-encode 50 dokumen ke ruang embedding...", 70),
    ("Menghitung proyeksi PCA 2D...", 95),
]
_progress = st.progress(0, text=_LOAD_STEPS[0][0])
bi_encoder = load_bi_encoder_cached()
_progress.progress(_LOAD_STEPS[0][1], text=_LOAD_STEPS[1][0])
cross_encoder = load_cross_encoder_cached()
_progress.progress(_LOAD_STEPS[1][1], text=_LOAD_STEPS[2][0])
doc_embeddings = build_doc_embeddings(
    bi_encoder, tuple(doc_texts), tuple(slang_dict.items())
)
_progress.progress(_LOAD_STEPS[2][1], text=_LOAD_STEPS[3][0])
embedding_pca = PCA(n_components=2, random_state=42).fit(doc_embeddings)
doc_coords_2d = embedding_pca.transform(doc_embeddings)
_progress.progress(100, text="Model semantik siap.")
time.sleep(0.3)
_progress.empty()


# --- Helpers ------------------------------------------------------------
def _relevance_badge(doc_id, query):
    """Badge relevansi ground-truth kalau query yang diketik cocok persis salah
    satu dari 5 ground-truth query — visualisasi konkret precision/recall."""
    rel_map = GROUND_TRUTH.get(query)
    if rel_map is None:
        return None
    rel = rel_map.get(doc_id, 0)
    if rel == 2:
        return "Relevan (grade 2)", "#7fd99a"
    elif rel == 1:
        return "Relevan sebagian (grade 1)", "#e8b84b"
    return "Tidak relevan (grade 0)", "#e8776d"


def _lexical_overlap(query, text):
    """Token-level overlap (case-insensitive) antara query dan teks dokumen,
    untuk visualisasi vocabulary gap antara pencarian leksikal vs semantik."""
    query_tokens = set(re.findall(r"[a-zA-Z]+", query.lower()))
    text_tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
    return sorted(query_tokens & text_tokens)


def _highlight_terms(text: str, terms: list) -> str:
    """Bungkus kata kueri yang cocok (whole-word, case-insensitive) dengan <mark>.
    Teks di-escape dulu supaya aman dirender sebagai HTML."""
    escaped = html.escape(str(text))
    if not terms:
        return escaped
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(
        r'<mark style="background:rgba(76,154,106,0.30);color:inherit;'
        r'border-radius:4px;padding:0 2px;">\1</mark>',
        escaped,
    )


def _render_document_text(text: str, query: str, highlight_on: bool):
    if highlight_on:
        overlap = _lexical_overlap(query, text)
        st.markdown(_highlight_terms(text, overlap), unsafe_allow_html=True)
    else:
        st.write(text)


# Low values sit near the dark surface (blends in), high values reach a
# bright mint-green. pandas' text_color_threshold auto-flips cell text
# between light/dark for contrast, so both ends stay legible.
_GRADIENT_CMAP = LinearSegmentedColormap.from_list(
    "green_accent", ["#242322", "#4c9a6a", "#7fd99a"]
)


def _gradient_table(dframe: pd.DataFrame, subset=None, formatter=None):
    """Styler dengan gradient warna (aksen hijau, sesuai skema warna aplikasi)
    pada kolom numerik — makin gelap, makin tinggi nilainya di kolom itu."""
    styler = dframe.style.background_gradient(cmap=_GRADIENT_CMAP, subset=subset, axis=0)
    if formatter:
        # subset dibatasi ke kolom yang sama dengan gradient — supaya formatter
        # angka (mis. "{:.4f}") tidak dipaksakan ke kolom non-numerik (mis. teks).
        styler = styler.format(formatter, subset=subset)
    return styler


def _filter_and_rank(rows: list, score_key: str, platforms: list, min_score: float,
                      top_k: int) -> list:
    """Terapkan filter Platform dan Skor minimum ke daftar hasil yang sudah
    terurut, lalu potong ke Top-K."""
    filtered = [
        r for r in rows
        if r[score_key] >= min_score and df["platform"].iloc[r["doc_id"]] in platforms
    ]
    return filtered[:top_k]


def _render_embedding_plot(query_coord, top_ids):
    """Visualisasi PCA 2D: posisi 50 dokumen, kueri, dan Top-5 hasil relatif
    satu sama lain — intuisi 'kedekatan makna' semantic search."""
    plot_df = pd.DataFrame(
        {
            "x": list(doc_coords_2d[:, 0]) + [query_coord[0]],
            "y": list(doc_coords_2d[:, 1]) + [query_coord[1]],
            "Tipe": [
                "Top-K Hasil" if i in top_ids else "Dokumen Lain"
                for i in range(len(doc_coords_2d))
            ] + ["Query"],
        }
    )
    st.scatter_chart(plot_df, x="x", y="y", color="Tipe", height=320)


# --- Renderers --------------------------------------------------------------
def _render_classic_results(query, top_k, platforms, min_score, highlight_on):
    query_clean = preprocess_text(query, slang_dict)
    results = search(
        query, vectorizer, tfidf_matrix, df, inverted_index, slang_dict, top_n=len(df)
    )
    filtered = _filter_and_rank(results, "score", platforms, min_score, top_k)

    if not filtered:
        st.info("Tidak ada dokumen yang cocok dengan kata kunci dan filter yang dipilih.")
        return

    st.caption(f"Ditemukan {len(filtered)} dokumen teratas yang relevan.")
    for rank, result in enumerate(filtered, start=1):
        with st.container(border=True):
            badge_html = ""
            badge = _relevance_badge(result["doc_id"], query)
            if badge is not None:
                label, color = badge
                badge_html = (
                    f'<span class="score-label" style="color:{color};">{label}</span>'
                )
            platform = df["platform"].iloc[result["doc_id"]]
            st.markdown(
                f'<span class="rank-badge">RANK {rank}</span>'
                f'<span class="score-label">Cosine Similarity: {result["score"]:.4f}</span>'
                f'<span class="score-label">{platform}</span>'
                f"{badge_html}",
                unsafe_allow_html=True,
            )
            st.markdown("**Teks Asli:**")
            st.write(result["original_text"])
            st.markdown("**Teks Setelah Preprocessing:**")
            _render_document_text(result["processed_text"], query_clean, highlight_on)
            overlap = _lexical_overlap(query_clean, result["processed_text"])
            if overlap:
                st.caption(
                    "Kata kueri yang cocok (overlap leksikal): "
                    + ", ".join(f"**{w}**" for w in overlap)
                )
            else:
                st.caption("Tidak ada overlap leksikal langsung dengan kueri.")

            with st.expander("Hasil Pembobotan Kata (Term, Tf, Df, N, Idf, Wdt)", icon=":material/functions:"):
                st.caption(
                    "Pembobotan tiap term kueri pada dokumen ini. "
                    "Idf = log10(N/Df) + 1; Wdt = Tf x Idf."
                )
                st.latex(r"Idf(t) = \log_{10}\left(\frac{N}{Df_t}\right) + 1")
                st.latex(r"W_{t,d} = Tf_{t,d} \times Idf(t)")
                weighting_df = pd.DataFrame(result["weighting_rows"])[
                    ["Term", "Tf", "Df", "N", "Idf", "Wdt"]
                ]
                st.dataframe(
                    _gradient_table(
                        weighting_df,
                        subset=["Tf", "Df", "Idf", "Wdt"],
                        formatter={"Idf": "{:.4f}", "Wdt": "{:.4f}"},
                    ),
                    width="stretch",
                    hide_index=True,
                )

            with st.expander("Vektor & Cosine Normalization", icon=":material/scatter_plot:"):
                norm_col1, norm_col2 = st.columns(2)
                with norm_col1:
                    st.metric("Raw Dot Product (D . Q)", f"{result['raw_dot_product']:.4f}")
                    st.metric(
                        "Document Vector Magnitude ||D||", f"{result['doc_magnitude']:.4f}"
                    )
                with norm_col2:
                    st.metric(
                        "Query Vector Magnitude ||Q||", f"{result['query_magnitude']:.4f}"
                    )
                    st.metric(
                        "Cosine Similarity (Normalized)", f"{result['score']:.4f}"
                    )
                st.latex(r"sim(D,Q) = \frac{D \cdot Q}{||D|| \times ||Q||}")
                denom = result["doc_magnitude"] * result["query_magnitude"]
                st.latex(
                    rf"sim(D,Q) = \frac{{{result['raw_dot_product']:.4f}}}"
                    rf"{{{result['doc_magnitude']:.4f} \times {result['query_magnitude']:.4f}}}"
                    rf" = \frac{{{result['raw_dot_product']:.4f}}}{{{denom:.4f}}} = {result['score']:.4f}"
                )


def _render_modern_results(query, top_k, platforms, min_score, highlight_on):
    candidates = semantic_search(
        query, bi_encoder, doc_embeddings, slang_dict, top_k=len(doc_texts)
    )
    candidates = [
        (doc_id, s) for doc_id, s in candidates if df["platform"].iloc[doc_id] in platforms
    ]
    if not candidates:
        st.info("Tidak ada dokumen pada platform yang dipilih.")
        return

    reranked_all = fuse_rerank_with_details(
        query, candidates, doc_texts, cross_encoder, alpha=0.8, top_k=len(candidates)
    )
    filtered = _filter_and_rank(reranked_all, "fused_score", platforms, min_score, top_k)

    if not filtered:
        st.info("Tidak ada dokumen yang cocok dengan kata kunci dan filter yang dipilih.")
        return

    query_clean = preprocess_text(query, slang_dict)
    query_embedding = np.asarray(bi_encoder.encode([query_clean]), dtype=float)[0]
    query_coord = embedding_pca.transform(query_embedding.reshape(1, -1))[0]
    top_ids = {row["doc_id"] for row in filtered}

    st.caption(
        f"Ditemukan {len(filtered)} dokumen teratas setelah retrieval (SBERT) "
        "dan reranking (Cross-Encoder)."
    )
    with st.expander("Visualisasi Embedding Space (PCA 2D)", icon=":material/analytics:"):
        st.caption(
            "Proyeksi 2D dari embedding seluruh 50 dokumen dan kueri ini (PCA). "
            "Jarak visual mendekati kedekatan makna semantik — kueri yang dekat "
            "secara visual dengan hasil Top-K menunjukkan retrieval yang konsisten "
            "dengan intuisi kemiripan makna."
        )
        _render_embedding_plot(query_coord, top_ids)
    for rank, row in enumerate(filtered, start=1):
        doc_id = row["doc_id"]
        with st.container(border=True):
            badge_html = ""
            badge = _relevance_badge(doc_id, query)
            if badge is not None:
                label, color = badge
                badge_html = (
                    f'<span class="score-label" style="color:{color};">{label}</span>'
                )
            platform = df["platform"].iloc[doc_id]
            st.markdown(
                f'<span class="rank-badge">RANK {rank}</span>'
                f'<span class="score-label">Fusion: {row["fused_score"]:.4f}</span>'
                f'<span class="score-label">Bi-Encoder: {row["raw_cosine"]:.4f}</span>'
                f'<span class="score-label">Cross-Encoder: {row["raw_ce"]:.4f}</span>'
                f'<span class="score-label">{platform}</span>'
                f"{badge_html}",
                unsafe_allow_html=True,
            )
            st.markdown("**Teks Asli:**")
            st.write(df["Kalimat_Asli"].iloc[doc_id])
            st.markdown("**Teks Setelah Preprocessing:**")
            _render_document_text(df["processed_text"].iloc[doc_id], query_clean, highlight_on)
            overlap = _lexical_overlap(query_clean, df["processed_text"].iloc[doc_id])
            if overlap:
                st.caption(
                    "Kata kueri yang cocok (overlap leksikal): "
                    + ", ".join(f"**{w}**" for w in overlap)
                )
            else:
                st.caption(
                    "Tidak ada overlap leksikal — ditemukan murni lewat kemiripan makna."
                )

            with st.expander("Tahap 1 — Bi-Encoder: Cosine Similarity", icon=":material/psychology:"):
                doc_vec = np.asarray(doc_embeddings[doc_id], dtype=float)
                dot = float(np.dot(query_embedding, doc_vec))
                norm_q = float(np.linalg.norm(query_embedding))
                norm_d = float(np.linalg.norm(doc_vec))
                st.latex(r"sim(q,d) = \frac{q \cdot d}{||q|| \times ||d||}")
                st.latex(
                    rf"sim(q,d) = \frac{{{dot:.4f}}}{{{norm_q:.4f} \times {norm_d:.4f}}}"
                    rf" = \frac{{{dot:.4f}}}{{{norm_q * norm_d:.4f}}} = {row['raw_cosine']:.4f}"
                )
                st.caption(
                    "q = embedding kueri, d = embedding dokumen (indoSBERT-large). "
                    "Skor ini dipakai untuk meranking seluruh kandidat (setelah filter "
                    "platform) sebelum reranking cross-encoder."
                )

            with st.expander("Tahap 2 — Cross-Encoder & Fusion", icon=":material/swap_horiz:"):
                st.latex(rf"CE_{{raw}}(q,d) = {row['raw_ce']:.4f}")
                st.caption(
                    "Skor cross-encoder mentah untuk pasangan (query, dokumen). "
                    "Dinormalisasi min-max relatif terhadap seluruh kandidat kueri ini "
                    "(setelah filter platform) sebelum digabung, agar skalanya sebanding "
                    "dengan cosine similarity."
                )
                st.latex(
                    rf"CE_{{norm}} = {row['norm_ce']:.4f}, \quad Cos_{{norm}} = {row['norm_cosine']:.4f}"
                )
                st.latex(r"Fused = \alpha \times CE_{norm} + (1-\alpha) \times Cos_{norm}")
                st.latex(
                    rf"Fused = 0.8 \times {row['norm_ce']:.4f} + 0.2 \times {row['norm_cosine']:.4f}"
                    rf" = {row['fused_score']:.4f}"
                )
                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    st.metric("Cosine Similarity (SBERT retrieval)", f"{row['raw_cosine']:.4f}")
                with s_col2:
                    st.metric("Skor Relatif (Fusion)", f"{row['fused_score']:.4f}")
                st.caption(
                    "Tahap 1 meranking seluruh kandidat (setelah filter platform) via "
                    "kemiripan embedding; Tahap 2 menggabungkan skor cosine bi-encoder "
                    "dan skor cross-encoder (fusion, alpha=0.8) untuk ranking akhir "
                    "Top-K. Kedua skor dinormalisasi min-max **relatif terhadap "
                    "kandidat kueri ini**, bukan skala absolut lintas-kueri — jangan "
                    "bandingkan skor fusion antar kueri yang berbeda secara langsung."
                )


# --- Sidebar filters ---------------------------------------------------------
PLATFORM_OPTIONS = sorted(df["platform"].unique().tolist())

with st.sidebar:
    st.markdown("### :material/tune: Filter Pencarian")
    systems = st.multiselect(
        "Sistem yang dibandingkan",
        ["Klasik (TF-IDF)", "Modern (SBERT + Rerank)"],
        default=["Klasik (TF-IDF)", "Modern (SBERT + Rerank)"],
        help="Pilih satu untuk melihat satu sistem saja, atau keduanya untuk "
        "membandingkan hasil klasik vs modern berdampingan.",
    )
    top_k = st.slider("Top-K hasil", min_value=1, max_value=50, value=5)
    platforms = st.multiselect(
        "Platform sumber", PLATFORM_OPTIONS, default=PLATFORM_OPTIONS
    )
    min_score = st.slider(
        "Skor minimum (relatif)", 0.0, 1.0, 0.0, 0.05,
        help="Ambang skor (cosine untuk Klasik, skor fusion untuk Modern) — "
        "dokumen di bawah nilai ini disembunyikan.",
    )
    highlight_on = st.checkbox("Sorot kata kunci yang cocok", value=True)
    show_ir_eval = st.checkbox(
        "Tampilkan Evaluasi IR (Tradisional vs Modern/Hybrid)",
        value=True,
        help="Jika kata kunci yang dicari persis sama dengan salah satu dari 5 "
        "ground-truth query (lihat tab Evaluasi), tampilkan perbandingan metrik "
        "IR (Precision, Recall, F-Measure, AP, RR, NDCG) antara sistem "
        "Tradisional (TF-IDF) dan Modern/Hybrid (SBERT + Cross-Encoder) untuk "
        "query tersebut.",
    )

# --- Tabs -------------------------------------------------------------------
tab_search, tab_index, tab_matrix, tab_eval = st.tabs(
    ["Pencarian", "Inverted Index", "Matriks TF-IDF", "Evaluasi"]
)

with tab_search:
    with st.form("search_form"):
        query_input = st.text_input("Masukkan kata kunci:")
        submitted = st.form_submit_button("Cari Dokumen", type="primary", width="stretch")

    if submitted:
        if not query_input.strip():
            st.warning("Masukkan kata kunci terlebih dahulu.")
            st.session_state.search_query = None
        else:
            st.session_state.search_query = query_input.strip()

    # Query kueri terakhir disimpan di session_state, bukan dibaca ulang dari
    # form — supaya mengubah filter (Top-K, platform, skor, highlight) langsung
    # merender ulang hasil pada rerun berikutnya, tanpa perlu menekan SEARCH lagi.
    active_query = st.session_state.get("search_query")
    if active_query:
        st.caption(
            f"Kata kunci setelah preprocessing: "
            f"**{preprocess_text(active_query, slang_dict)}**"
        )

        if show_ir_eval:
            if active_query in GROUND_TRUTH:
                with st.spinner("Menghitung metrik IR untuk query ini..."):
                    classic_row = evaluate_query(
                        active_query,
                        lambda q, k: rank_classic(q, vectorizer, tfidf_matrix, slang_dict, k),
                    )
                    stage1_row = evaluate_query(
                        active_query,
                        lambda q, k: rank_stage1_only(
                            q, bi_encoder, doc_embeddings, slang_dict, k
                        ),
                    )
                    modern_row = evaluate_query(
                        active_query,
                        lambda q, k: rank_modern(
                            q, bi_encoder, doc_embeddings, cross_encoder, doc_texts,
                            slang_dict, k,
                        ),
                    )
                eval_metric_cols = [
                    "Precision@5", "Recall@5", "F-Measure@5", "AP", "RR", "NDCG@5", "NDCG@10",
                ]
                eval_df = pd.DataFrame(
                    [
                        {"Sistem": "A — Tradisional (TF-IDF)", **classic_row},
                        {"Sistem": "B, Tahap 1 — Modern (bi-encoder saja)", **stage1_row},
                        {"Sistem": "B — Modern/Hybrid (bi-encoder + cross-encoder)", **modern_row},
                    ]
                )
                st.markdown("##### :material/query_stats: Evaluasi IR: Tradisional vs Modern/Hybrid (query ini)")
                st.caption(
                    "Query ini cocok persis dengan salah satu ground-truth — metrik "
                    "di bawah dihitung langsung dari relevansi yang sudah dinilai "
                    "(bukan estimasi), di cutoff Top-5 (kecuali NDCG@10)."
                )
                st.dataframe(
                    _gradient_table(
                        eval_df, subset=eval_metric_cols,
                        formatter={c: "{:.4f}" for c in eval_metric_cols},
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption(
                    "Evaluasi IR: ketik salah satu dari 5 ground-truth query (lihat "
                    "tab Evaluasi) untuk melihat perbandingan metrik Tradisional vs "
                    "Modern/Hybrid pada query ini."
                )

        if not systems:
            st.warning("Pilih minimal satu sistem untuk ditampilkan.")
        elif not platforms:
            st.warning("Pilih minimal satu platform sumber.")
        else:
            show_classic = "Klasik (TF-IDF)" in systems
            show_modern = "Modern (SBERT + Rerank)" in systems
            if show_classic and show_modern:
                col_classic, col_modern = st.columns(2)
                with col_classic:
                    st.markdown("#### :material/book_4: A — Klasik (TF-IDF)")
                    _render_classic_results(active_query, top_k, platforms, min_score, highlight_on)
                with col_modern:
                    st.markdown("#### :material/psychology: B — Modern (SBERT + Rerank)")
                    with st.spinner("Memproses pencarian semantik..."):
                        _render_modern_results(active_query, top_k, platforms, min_score, highlight_on)
            elif show_classic:
                _render_classic_results(active_query, top_k, platforms, min_score, highlight_on)
            else:
                with st.spinner("Memproses pencarian semantik..."):
                    _render_modern_results(active_query, top_k, platforms, min_score, highlight_on)

with tab_index:
    st.markdown("#### :material/data_object: Inverted Index")
    st.caption(
        "Struktur inti sistem IR: memetakan tiap term unik (hasil preprocessing — "
        "case folding, stopword removal, stemming) ke daftar dokumen yang "
        "mengandunginya beserta frekuensinya (posting list)."
    )
    index_search = st.text_input("Cari term...", key="inv_index_search")

    index_rows = []
    for term in sorted(inverted_index.keys()):
        if index_search and index_search.lower() not in term.lower():
            continue
        postings = inverted_index[term]
        posting_str = ", ".join(
            f"{doc_id}:{tf}" for doc_id, tf in sorted(postings.items())
        )
        index_rows.append(
            {
                "Term": term,
                "Document Frequency (Df)": len(postings),
                "Posting List (doc_id:tf)": posting_str,
            }
        )

    st.caption(f"Menampilkan {len(index_rows)} dari {len(inverted_index)} term unik.")
    st.dataframe(
        _gradient_table(pd.DataFrame(index_rows), subset=["Document Frequency (Df)"]),
        width="stretch",
        hide_index=True,
        height=500,
    )

with tab_matrix:
    st.markdown("#### :material/functions: Matriks TF-IDF")
    st.caption(
        "Matriks TF-IDF (sklearn TfidfVectorizer, sublinear_tf=True) yang benar-benar "
        "dipakai untuk cosine similarity pada sistem Klasik — beda dari tabel "
        "pembobotan manual (Term/Tf/Df/N/Idf/Wdt) di tab Pencarian yang bersifat "
        "ilustratif per hasil pencarian. Baris = dokumen, kolom = term."
    )
    feature_names = list(vectorizer.get_feature_names_out())
    matrix_search = st.text_input("Cari term (kolom)...", key="tfidf_matrix_search")
    if matrix_search:
        cols = [t for t in feature_names if matrix_search.lower() in t.lower()]
    else:
        cols = feature_names

    st.caption(f"Menampilkan {len(cols)} dari {len(feature_names)} term (kolom).")
    if cols:
        term_to_idx = {t: i for i, t in enumerate(feature_names)}
        col_indices = [term_to_idx[c] for c in cols]
        dense_matrix = tfidf_matrix.toarray()[:, col_indices]
        matrix_df = pd.DataFrame(dense_matrix, columns=cols).round(4)
        matrix_df.insert(0, "Dokumen", [f"D{i}" for i in range(len(matrix_df))])
        st.dataframe(
            _gradient_table(matrix_df, subset=cols, formatter="{:.4f}"),
            width="stretch",
            hide_index=True,
            height=500,
        )
    else:
        st.info("Tidak ada term yang cocok dengan pencarian.")

with tab_eval:
    st.markdown("#### :material/query_stats: Perbandingan Sistem: Klasik vs Modern")
    st.caption(
        f"Metrik ranking-aware atas {len(GROUND_TRUTH)} ground-truth query. "
        "MAP dan MRR di cutoff Top-5; NDCG@5 dan NDCG@10 mengukur kualitas urutan "
        "dengan relevansi bertingkat pada dua cutoff berbeda."
    )
    st.caption(
        "Ground truth dinilai graded (0/1/2), tapi MAP dan MRR memakai relevansi "
        "**biner** — dokumen dianggap relevan bila grade > 0 (grade 1 dan 2 "
        "diperlakukan sama), sesuai konvensi standar metrik tersebut. Hanya NDCG@5 "
        "dan NDCG@10 yang memakai skala penuh 0/1/2."
    )

    if st.button("Hitung Metrik Evaluasi", icon=":material/query_stats:", type="primary"):
        with st.spinner("Menghitung metrik untuk ketiga sistem..."):
            classic_metrics, classic_rows = evaluate_system(
                lambda q, top_k: rank_classic(q, vectorizer, tfidf_matrix, slang_dict, top_k)
            )
            stage1_metrics, stage1_rows = evaluate_system(
                lambda q, top_k: rank_stage1_only(
                    q, bi_encoder, doc_embeddings, slang_dict, top_k
                )
            )
            modern_metrics, modern_rows = evaluate_system(
                lambda q, top_k: rank_modern(
                    q, bi_encoder, doc_embeddings, cross_encoder, doc_texts,
                    slang_dict, top_k,
                )
            )

        comparison = pd.DataFrame(
            [
                {"Sistem": "A — TF-IDF (baseline)", **classic_metrics},
                {"Sistem": "B, Tahap 1 — IndoSBERT saja (sebelum rerank)", **stage1_metrics},
                {"Sistem": "B — IndoSBERT + Cross-Encoder (hasil akhir)", **modern_metrics},
            ]
        )
        metric_cols = [
            "Precision@5", "Recall@5", "F-Measure@5", "MAP", "MRR", "NDCG@5", "NDCG@10",
        ]
        comparison_numeric = comparison.set_index("Sistem")[metric_cols]

        st.dataframe(
            _gradient_table(
                comparison, subset=metric_cols,
                formatter={col: "{:.4f}" for col in metric_cols},
            ),
            width="stretch",
            hide_index=True,
        )

        st.caption(
            "Precision@5/Recall@5/F-Measure@5 memakai relevansi biner (grade > 0) "
            "di Top-5, dihitung untuk ketiga sistem — termasuk Tahap 1 (bi-encoder "
            "saja) dan hasil akhir (bi-encoder + cross-encoder) — agar kontribusi "
            "tiap tahap juga terlihat pada metrik klasik ini, bukan hanya MAP/MRR/NDCG."
        )
        st.caption(
            "Ablasi internal Sistem B: selisih baris 1→2 menunjukkan kontribusi "
            "retrieval semantik (bi-encoder) dibanding TF-IDF; selisih baris 2→3 "
            "menunjukkan kontribusi tambahan reranking (cross-encoder) di atas "
            "retrieval semantik saja — menjawab RQ2 (kontribusi tahap reranking) "
            "secara langsung."
        )

        st.markdown("##### :material/query_stats: Grafik Perbandingan Metrik")
        st.bar_chart(comparison_numeric, height=320)

        st.markdown("##### :material/experiment: Detail Per-Query")
        st.caption(
            "Karena jumlah query sedikit (5), rata-rata di tabel atas bisa rentan "
            "fluktuasi satu query ekstrem — breakdown ini menunjukkan AP/RR/Precision/"
            "Recall/F-Measure/NDCG tiap query secara individual, sesuai prinsip "
            "'laporkan per-query' di proposal."
        )
        per_query_tabs = st.tabs(
            ["A — TF-IDF", "B, Tahap 1", "B — Hasil Akhir"]
        )
        per_query_cols = (
            "AP", "RR", "Precision@5", "Recall@5", "F-Measure@5", "NDCG@5", "NDCG@10",
        )
        for tab, rows in zip(
            per_query_tabs, (classic_rows, stage1_rows, modern_rows)
        ):
            with tab:
                rows_df = pd.DataFrame(rows)
                st.dataframe(
                    _gradient_table(
                        rows_df, subset=list(per_query_cols),
                        formatter={col: "{:.4f}" for col in per_query_cols},
                    ),
                    width="stretch",
                    hide_index=True,
                )

        st.markdown("##### :material/target: Ground-truth Queries yang Dievaluasi")
        st.caption(
            "3 query in-domain (ada dokumen relevan di korpus vaksin campak) dan "
            "2 query out-of-domain (sengaja tidak dibahas di korpus — mengecek "
            "apakah sistem jujur mengembalikan skor rendah, bukan memaksakan "
            "dokumen bertopik dekat seolah relevan)."
        )
        for i, q in enumerate(GROUND_TRUTH.keys(), start=1):
            st.markdown(f"{i}. {q}")

        score_labels = {2: "Sangat Relevan", 1: "Relevan Sebagian"}
        gt_rows = []
        for q, rel in GROUND_TRUTH.items():
            by_score = {}
            for doc_id, score in rel.items():
                by_score.setdefault(score, []).append(doc_id)
            if not by_score:
                gt_rows.append(
                    {
                        "Query": q,
                        "Document Relevance": "(tidak ada dokumen relevan — out-of-domain)",
                        "Score (0-2)": 0,
                        "Deskripsi Nilai": "Tidak Relevan",
                    }
                )
                continue
            for score in sorted(by_score.keys(), reverse=True):
                doc_ids = sorted(by_score[score])
                gt_rows.append(
                    {
                        "Query": q,
                        "Document Relevance": ", ".join(f"D{d}" for d in doc_ids),
                        "Score (0-2)": score,
                        "Deskripsi Nilai": score_labels.get(score, "Tidak Relevan"),
                    }
                )
        gt_df = pd.DataFrame(gt_rows)
        st.dataframe(
            _gradient_table(gt_df, subset=["Score (0-2)"]),
            width="stretch",
            hide_index=True,
            height=400,
        )
