from pathlib import Path
import re
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predictor import extract_models_from_bundle, load_bundle, predict_with_model

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

# if error ->
# Remove-Item -Recurse -Force venv
# deactivate


# python -m venv venv
# .\venv\Scripts\activate
# pip install -r requirements.txt


# run with this command --> python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
#                           uvicorn main:app --host 0.0.0.0 --port $PORT

def _infer_chunk_size(bundle_chunk_size: Any, stem: str) -> int | None:
    if bundle_chunk_size is not None:
        try:
            return int(bundle_chunk_size)
        except (ValueError, TypeError):
            pass

    match = re.search(r"\b(250|500|750|1000)\b|_(250|500|750|1000)(?:_|$)", stem)
    if match:
        matched = match.group(1) or match.group(2)
        return int(matched)
    return None


MODEL_REGISTRY: dict[str, dict[str, Any]] = {}

if MODELS_DIR.exists():
    # 1. Traditional ML bundles (.pkl)
    for pkl_path in sorted(MODELS_DIR.glob("*.pkl")):
        bundle = load_bundle(pkl_path)
        chunk_size = _infer_chunk_size(bundle.get("chunk_size"), pkl_path.stem)
        unpacked = extract_models_from_bundle(bundle)

        for model_key, entry in unpacked.items():
            resolved_chunk = entry.get("chunk_size") if entry.get("chunk_size") is not None else chunk_size
            entry["type"] = "sklearn"
            entry["chunk_size"] = resolved_chunk
            entry["meta"]["chunk_size"] = resolved_chunk

            base_key = f"{model_key}_{resolved_chunk}" if resolved_chunk is not None else model_key
            final_key = base_key if base_key not in MODEL_REGISTRY else f"{pkl_path.stem}_{model_key}"
            MODEL_REGISTRY[final_key] = entry

app = FastAPI(
    title="Bengali Authorship Attribution API",
    version="1.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://bornorekha-frontend.vercel.app",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictPayload(BaseModel):
    text: str = Field(..., min_length=10, description="Bengali text to attribute")
    model: str = Field(..., description="Selected model key")
    chunk_size: int | None = Field(default=None, description="Selected chunk size (e.g., 250, 500)")


@app.get("/health")
def health_check():
    available_chunks = sorted(
        {
            entry["chunk_size"]
            for entry in MODEL_REGISTRY.values()
            if entry.get("chunk_size") is not None
        }
    )
    return {
        "status": "ok",
        "loaded_models": list(MODEL_REGISTRY.keys()),
        "available_chunk_sizes": available_chunks,
    }


@app.get("/models")
def get_models():
    models_list = []
    chunk_sizes_set: set[int] = set()

    for key, entry in MODEL_REGISTRY.items():
        est = entry["estimator"]
        c_size = entry.get("chunk_size")
        if c_size is not None:
            chunk_sizes_set.add(c_size)

        models_list.append(
            {
                "id": key,
                "name": entry["label"],
                "chunk_size": c_size,
                "available": True,
                "features_expected": int(getattr(est, "n_features_in_", 0)),
            }
        )

    return {
        "models": models_list,
        "chunk_sizes": sorted(chunk_sizes_set),
    }


@app.post("/predict")
def predict(payload: PredictPayload):
    cleaned_input = payload.text.strip()
    if len(cleaned_input) < 10:
        raise HTTPException(status_code=400, detail="Input text must be at least 10 characters.")

    if payload.model not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{payload.model}' is not loaded. "
                f"Currently loaded: {list(MODEL_REGISTRY.keys())}"
            ),
        )

    entry = MODEL_REGISTRY[payload.model]
    if payload.chunk_size is not None and entry.get("chunk_size") != payload.chunk_size:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Model '{payload.model}' belongs to chunk_size={entry.get('chunk_size')}, "
                f"not requested chunk_size={payload.chunk_size}."
            ),
        )

    try:
        output = predict_with_model(cleaned_input, entry)

        return {
            "model_id": payload.model,
            "model_name": entry["label"],
            "chunk_size": entry.get("chunk_size"),
            **output,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc