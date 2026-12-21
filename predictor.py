from pathlib import Path
from typing import Any
import cloudpickle
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from feature_extraction import (
    extract_basic_lexical_features,
    extract_character_statistics,
    extract_entropy_features,
    extract_lexical_diversity_indices,
    extract_vocabulary_features,
    paragraph_tokenize,
    preprocess_text,
    sentence_tokenize,
    word_tokenize,
)

AUTHOR_MAP = {
    0: "Iswarchandra Vidyasagar",
    1: "Bankimchandra Chattopadhyay",
    2: "Rabindranath Tagore",
    3: "Saratchandra Chattopadhyay",
    4: "Bibhutibhushan Bandyopadhyay",
    5: "Jibanananda Das",
    6: "Kazi Nazrul Islam",
}


def load_bundle(pkl_path: str | Path) -> dict[str, Any]:
    path = Path(pkl_path)
    with path.open("rb") as f:
        return cloudpickle.load(f)


def extract_models_from_bundle(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """
    Returns {model_key: {"label": friendly_name, "chunk_size": chunk_size, "estimator": clf, "meta": shared_meta}}
    for multi-model bundles OR legacy single-model bundles.
    """

    word_vec = bundle["word_vectorizer"]
    char_vec = bundle["char_vectorizer"]

    # Rebind custom functions with local Python bytecode if they were pickled from Colab
    if getattr(word_vec, "preprocessor", None) is not None:
        word_vec.preprocessor = preprocess_text
    if getattr(word_vec, "tokenizer", None) is not None:
        word_vec.tokenizer = word_tokenize
    if getattr(char_vec, "preprocessor", None) is not None:
        char_vec.preprocessor = preprocess_text
        
    chunk_size = bundle.get("chunk_size")
    shared_meta = {
        "chunk_size": chunk_size,
        "word_vectorizer": bundle["word_vectorizer"],
        "char_vectorizer": bundle["char_vectorizer"],
        "scaler": bundle.get("scaler"),
        "scale_features": bundle.get("scale_features", []),
        "numeric_cols": bundle["numeric_cols"],
        "label_encoder": bundle.get("label_encoder"),
    }

    extracted: dict[str, dict[str, Any]] = {}
    custom_labels: dict[str, str] = bundle.get("model_labels", {})

    if "models" in bundle and isinstance(bundle["models"], dict):
        for key, est in bundle["models"].items():
            default_label = key.replace("_", " ").title()
            extracted[key] = {
                "label": custom_labels.get(key, default_label),
                "chunk_size": chunk_size,
                "estimator": est,
                "meta": shared_meta,
            }
    elif "model" in bundle:
        est = bundle["model"]
        est_name = type(est).__name__
        extracted["linear_svc"] = {
            "label": custom_labels.get("linear_svc", f"{est_name} (TF-IDF + Stylometry)"),
            "chunk_size": chunk_size,
            "estimator": est,
            "meta": shared_meta,
        }

    return extracted


def _ensure_sklearn_compat(model: Any) -> None:
    if type(model).__name__ == "LogisticRegression":
        current = getattr(model, "multi_class", None)
        if not current or current == "deprecated":
            model.multi_class = "auto"


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def _decode_class(class_val: Any, label_encoder: Any) -> str:
    if label_encoder is not None:
        try:
            decoded = label_encoder.inverse_transform([class_val])[0]
        except Exception:
            decoded = class_val
    else:
        decoded = class_val

    try:
        idx = int(decoded)
        return AUTHOR_MAP.get(idx, str(decoded))
    except (ValueError, TypeError):
        return str(decoded)


def extract_all_features(raw_text: str, numeric_cols: list[str]) -> tuple[str, pd.DataFrame]:
    clean_text = preprocess_text(raw_text)
    tokens = word_tokenize(clean_text)
    sentences = sentence_tokenize(clean_text)
    paragraphs = paragraph_tokenize(raw_text)

    base_df = pd.DataFrame(
        [
            {
                "text": raw_text,
                "clean_text": clean_text,
                "tokens": tokens,
                "sentences": sentences,
                "paragraphs": paragraphs,
            }
        ]
    )

    df = extract_basic_lexical_features(base_df)
    df = extract_vocabulary_features(df)
    df = extract_lexical_diversity_indices(df)
    df = extract_entropy_features(df)
    df = extract_character_statistics(df)

    aligned = df.reindex(columns=numeric_cols, fill_value=0.0).copy()
    for col in aligned.columns:
        aligned[col] = pd.to_numeric(aligned[col], errors="coerce")

    aligned = aligned.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float64)
    return clean_text, aligned


def _compute_probabilities(model: Any, X_final: Any, pred_raw: Any) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X_final)[0], dtype=np.float64)

    if hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(X_final)[0], dtype=np.float64)
        if raw_scores.ndim == 0:
            return np.array(
                [1.0 / (1.0 + np.exp(raw_scores)), 1.0 / (1.0 + np.exp(-raw_scores))],
                dtype=np.float64,
            )
        return _softmax(raw_scores)

    probs = np.zeros(len(model.classes_), dtype=np.float64)
    pred_idx = list(model.classes_).index(pred_raw)
    probs[pred_idx] = 1.0
    return probs


def predict_with_model(raw_text: str, model_entry: dict[str, Any]) -> dict[str, Any]:
    model = model_entry["estimator"]
    _ensure_sklearn_compat(model)
    meta = model_entry["meta"]

    scaler = meta.get("scaler")
    word_vec = meta["word_vectorizer"]
    char_vec = meta["char_vectorizer"]
    label_enc = meta.get("label_encoder")
    numeric_cols: list[str] = meta["numeric_cols"]
    scale_features: list[str] = meta.get("scale_features", [])

    clean_text, num_df = extract_all_features(raw_text, numeric_cols)

    if scaler is not None:
        n_scaler_in = getattr(scaler, "n_features_in_", None)
        valid_scale_cols = [c for c in scale_features if c in num_df.columns]
        if n_scaler_in == len(valid_scale_cols) and len(valid_scale_cols) > 0:
            num_df[valid_scale_cols] = scaler.transform(num_df[valid_scale_cols])
        elif n_scaler_in == len(numeric_cols):
            num_df[numeric_cols] = scaler.transform(num_df[numeric_cols])

    X_num = csr_matrix(num_df.values)
    X_word = word_vec.transform([clean_text])
    X_char = char_vec.transform([clean_text])

    X_final = hstack([X_num, X_word, X_char], format="csr")

    expected_n = getattr(model, "n_features_in_", None)
    if expected_n is not None and X_final.shape[1] != expected_n:
        raise ValueError(
            f"Feature count mismatch: got {X_final.shape[1]}, model expects {expected_n}"
        )

    pred_raw = model.predict(X_final)[0]
    predicted_author = _decode_class(pred_raw, label_enc)

    classes = getattr(model, "classes_", [pred_raw])
    probs = _compute_probabilities(model, X_final, pred_raw)

    rankings = []
    for i, cls_val in enumerate(classes):
        author = _decode_class(cls_val, label_enc)
        conf = round(float(probs[i]) * 100.0, 2) if i < len(probs) else 0.0
        rankings.append({"author": author, "confidence": conf})
    rankings.sort(key=lambda r: r["confidence"], reverse=True)

    return {
        "chunk_size": model_entry.get("chunk_size"),
        "predicted_author": predicted_author,
        "confidence": rankings[0]["confidence"] if rankings else None,
        "rankings": rankings,
        "text_stats": {
            "word_count": int(len(word_tokenize(clean_text))),
            "char_count": int(len(clean_text)),
            "sentence_count": int(len(sentence_tokenize(clean_text))),
            "paragraph_count": int(len(paragraph_tokenize(raw_text))),
        },
    }