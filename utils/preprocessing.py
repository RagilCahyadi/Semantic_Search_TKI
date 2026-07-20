import re
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

nltk.download("stopwords", quiet=True)

DOMAIN_DICT = {
    "ori": "ori",
    "mr": "mr",
    "kipi": "kipi",
    "bpom": "bpom",
    "nakes": "nakes",
    "rsia": "rsia",
    "dsa": "dsa",
    "ipv": "ipv",
    "vaksinasi": "vaksin",
    "vaksinasinya": "vaksin",
    "divaksin": "vaksin",
    "divaksinasi": "vaksin",
    "vaksinnya": "vaksin",
    "vaksinya": "vaksin",
    "menindaklanjuti": "tindak lanjut",
    "ditindaklanjuti": "tindak lanjut",
    "tindaklanjut": "tindak lanjut",
    "bertanggungjawab": "tanggung jawab",
    "pertanggungjawaban": "tanggung jawab",
    "menggarisbawahi": "garis bawah",
}

_stemmer = None
_stop_words = None


def _get_stemmer():
    global _stemmer
    if _stemmer is None:
        factory = StemmerFactory()
        _stemmer = factory.create_stemmer()
    return _stemmer


def _get_stop_words():
    global _stop_words
    if _stop_words is None:
        words = set(stopwords.words("indonesian"))
        words.update({"kalau", "sih", "nya", "yg", "gue", "gw", "gwe"})
        _stop_words = words
    return _stop_words


STOP_WORDS = _get_stop_words()


def case_folding(text: str) -> str:
    return str(text).lower()


def clean_text(text: str) -> str:
    text = re.sub(r"[-.,?!\n]", " ", text)
    return re.sub(r"[^a-zA-Z\s]", "", text)


def tokenization(text: str) -> list:
    return text.split()


def normalize_text(tokens: list, slang_dict: dict) -> list:
    result = []
    for token in tokens:
        if token in DOMAIN_DICT:
            result.append(DOMAIN_DICT[token])
        else:
            result.append(slang_dict.get(token, token))
    return result


def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOP_WORDS]


def stemming(tokens: list) -> list:
    stemmer = _get_stemmer()
    return stemmer.stem(" ".join(tokens)).split()


def preprocess_text(text: str, slang_dict: dict) -> str:
    text = case_folding(text)
    text = clean_text(text)
    tokens = tokenization(text)
    tokens = normalize_text(tokens, slang_dict)
    tokens = remove_stopwords(tokens)
    tokens = stemming(tokens)
    return " ".join(tokens)
