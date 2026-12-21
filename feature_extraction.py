
import re
import unicodedata
import numpy as np
import pandas as pd
from collections import Counter


# ==========================================================
# TEXT PREPROCESSING
# ==========================================================

def preprocess_text(text):
    """
    Clean text while preserving stylometric information.
    """

    if not isinstance(text, str):
        return ""

    # 1. UTF-8 Encoding
    text = text.encode("utf-8", errors="ignore").decode("utf-8")

    # 2. Remove HTML/XML Tags
    text = re.sub(r"<[^>]+>", " ", text)

    # 3. Unicode Normalization
    text = unicodedata.normalize("NFC", text)

    # 4. Remove Tabs
    text = re.sub(r"\t+", " ", text)

    # 5. Normalize Newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 6. Remove Extra Spaces
    text = re.sub(r"[ ]{2,}", " ", text)

    # 7. Remove Empty Lines
    text = re.sub(r"\n\s*\n+", "\n", text)

    # 8. Normalize Punctuation Spacing
    text = re.sub(r"\s+([।?!,:;])", r"\1", text)
    text = re.sub(r"([।?!,:;])\s+", r"\1 ", text)

    return text.strip()


# ==========================================================
# TOKENIZATION FUNCTIONS
# ==========================================================

def sentence_tokenize(text):
    return [
        s.strip()
        for s in re.split(r"[।?!]+", text)
        if s.strip()
    ]


def paragraph_tokenize(text):
    return [
        p.strip()
        for p in text.split("\n")
        if p.strip()
    ]


def word_tokenize(text):
    return text.split()


from statistics import mean


# ==========================================================
# BASIC LEXICAL FEATURES — NOTEBOOK CELL 40
# ==========================================================

def average_sentence_length(sentences):
    if not sentences:
        return 0.0

    sentence_lengths = [len(sentence.split()) for sentence in sentences]
    return mean(sentence_lengths)


def average_paragraph_length(paragraphs):
    if not paragraphs:
        return 0.0

    paragraph_lengths = [len(paragraph.split()) for paragraph in paragraphs]
    return mean(paragraph_lengths)


def extract_basic_lexical_features(df):
    df = df.copy()

    df["word_length"] = df["tokens"].apply(len)
    df["char_length"] = df["clean_text"].str.len()

    df["avg_word_length"] = df["tokens"].apply(
        lambda tokens:
            np.mean([len(word) for word in tokens])
            if len(tokens) > 0 else 0.0
    )

    df["avg_sentence_length"] = df["sentences"].apply(
        average_sentence_length
    )

    df["avg_paragraph_length"] = df["paragraphs"].apply(
        average_paragraph_length
    )

    return df


# ==========================================================
# VOCABULARY RICHNESS — NOTEBOOK CELL 42
# ==========================================================

def type_token_ratio(tokens):
    N = len(tokens)

    if N == 0:
        return 0.0

    V = len(set(tokens))
    return V / N


def hapax_legomena_ratio(tokens):
    N = len(tokens)

    if N == 0:
        return 0.0

    freq = Counter(tokens)
    V1 = sum(1 for f in freq.values() if f == 1)

    return V1 / N


def hapax_dislegomena_ratio(tokens):
    N = len(tokens)

    if N == 0:
        return 0.0

    freq = Counter(tokens)
    V2 = sum(1 for f in freq.values() if f == 2)

    return V2 / N


def extract_vocabulary_features(df):
    df = df.copy()

    df["type_token_ratio"] = df["tokens"].apply(type_token_ratio)
    df["hapax_legomena_ratio"] = df["tokens"].apply(hapax_legomena_ratio)
    df["hapax_dislegomena_ratio"] = df["tokens"].apply(
        hapax_dislegomena_ratio
    )

    return df


# ==========================================================
# LEXICAL DIVERSITY INDICES — NOTEBOOK CELL 44
# ==========================================================

def yules_k(tokens):
    N = len(tokens)

    if N <= 1:
        return 0.0

    freq = Counter(tokens)
    freq_of_freq = Counter(freq.values())

    M2 = sum((f ** 2) * v for f, v in freq_of_freq.items())

    return 10000 * (M2 - N) / (N ** 2)


def honores_r(tokens):
    N = len(tokens)

    if N <= 1:
        return 0.0

    freq = Counter(tokens)
    V = len(freq)
    V1 = sum(1 for c in freq.values() if c == 1)

    if V == 0 or V == V1:
        return 0.0

    return (100 * np.log(N)) / (1 - (V1 / V))


def sichels_s(tokens):
    if len(tokens) == 0:
        return 0.0

    freq = Counter(tokens)
    V = len(freq)

    if V == 0:
        return 0.0

    V2 = sum(1 for c in freq.values() if c == 2)
    return V2 / V


def brunets_w(tokens):
    N = len(tokens)

    if N <= 1:
        return 0.0

    V = len(set(tokens))
    a = 0.172

    return N ** (V ** (-a))


def extract_lexical_diversity_indices(df):
    df = df.copy()

    df["yules_k"] = df["tokens"].apply(yules_k)
    df["honores_r"] = df["tokens"].apply(honores_r)
    df["sichels_s"] = df["tokens"].apply(sichels_s)
    df["brunets_w"] = df["tokens"].apply(brunets_w)

    return df


# ==========================================================
# SHANNON ENTROPY — NOTEBOOK CELL 46
# ==========================================================

def shannon_lexical_entropy(tokens):
    N = len(tokens)

    if N == 0:
        return 0.0

    frequencies = Counter(tokens)

    probabilities = np.array(
        list(frequencies.values()),
        dtype=np.float64
    ) / N

    entropy = -np.sum(probabilities * np.log2(probabilities))

    return float(entropy)


def extract_entropy_features(df):
    df = df.copy()

    df["shannon_entropy"] = df["tokens"].apply(
        shannon_lexical_entropy
    )

    return df

# Cell 48 - Character Statistics

def average_character_per_word(tokens):
    if not tokens:
        return 0.0

    return np.mean([len(token) for token in tokens])


def uppercase_ratio(text):
    if not isinstance(text, str) or not text:
        return 0.0

    return sum(ch.isupper() for ch in text) / len(text)


def digit_frequency(text):
    if not isinstance(text, str) or not text:
        return 0.0

    return sum(ch.isdigit() for ch in text) / len(text)


def whitespace_ratio(text):
    if not isinstance(text, str) or not text:
        return 0.0

    return sum(ch.isspace() for ch in text) / len(text)


def extract_character_statistics(df):
    df = df.copy()

    df["avg_character_per_word"] = df["tokens"].apply(
        average_character_per_word
    )

    df["uppercase_ratio"] = df["clean_text"].apply(
        uppercase_ratio
    )

    df["digit_frequency"] = df["clean_text"].apply(
        digit_frequency
    )

    df["whitespace_ratio"] = df["clean_text"].apply(
        whitespace_ratio
    )

    return df