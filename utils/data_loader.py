import os
import pandas as pd
import streamlit as st
from utils.preprocessing import preprocess_text
from utils.indexing import create_inverted_index
from utils.retrieval import build_vectorizer

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "data.csv")
LEXICON_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "colloquial-indonesian-lexicon.csv"
)


def _extract_platform(url: str) -> str:
    """Deteksi platform media sosial dari URL kolom Sumber."""
    url = str(url).lower()
    if "x.com" in url or "twitter.com" in url:
        return "Twitter/X"
    if "instagram.com" in url:
        return "Instagram"
    if "facebook.com" in url or "fb.com" in url:
        return "Facebook"
    return "Lainnya"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    if "No" in df.columns:
        df = df.drop("No", axis=1)
    if "Sumber" in df.columns:
        df["platform"] = df["Sumber"].apply(_extract_platform)
    else:
        df["platform"] = "Lainnya"
    return df


def load_lexicon() -> dict:
    df_kamus = pd.read_csv(LEXICON_PATH)
    df_kamus["slang"] = df_kamus["slang"].astype(str)
    df_kamus["formal"] = df_kamus["formal"].astype(str)
    return dict(zip(df_kamus["slang"], df_kamus["formal"]))


@st.cache_resource
def initialize_engine():
    df = load_data()
    slang_dict = load_lexicon()

    df["processed_text"] = df["Kalimat_Asli"].apply(
        lambda text: preprocess_text(text, slang_dict)
    )

    processed_dict = df["processed_text"].to_dict()
    inverted_index = create_inverted_index(processed_dict)

    corpus = df["processed_text"].tolist()
    vectorizer, tfidf_matrix = build_vectorizer(corpus)

    return df, slang_dict, inverted_index, vectorizer, tfidf_matrix
