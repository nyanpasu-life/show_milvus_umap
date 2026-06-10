"""Dense query embedding via HuggingFace SentenceTransformer models."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "microsoft/harrier-oss-v1-270m"

_model: Optional[SentenceTransformer] = None
_model_name: Optional[str] = None
_device: Optional[str] = None


def _resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_loaded_model_name() -> Optional[str]:
    return _model_name


def _needs_trust_remote_code(model_name: str) -> bool:
    return "nemotron" in model_name.lower()


def _is_nemotron_vl_embed(model_name: str) -> bool:
    lower = model_name.lower()
    return "nemotron" in lower and "embed" in lower and "vl" in lower


def load_model(model_name: Optional[str] = None) -> SentenceTransformer:
    global _model, _model_name, _device

    resolved = (model_name or DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
    if _model is not None and _model_name == resolved:
        return _model

    if _model is not None:
        del _model
        _model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _device = _resolve_device()
    st_kwargs: dict = {
        "model_kwargs": {"dtype": "auto"},
        "device": _device,
    }
    if _needs_trust_remote_code(resolved):
        st_kwargs["trust_remote_code"] = True

    _model = SentenceTransformer(resolved, **st_kwargs)
    _model_name = resolved
    return _model


def get_harrier_model() -> SentenceTransformer:
    return load_model(DEFAULT_MODEL_NAME)


def normalize_fp32_embedding(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    arr = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


def _encode_kwargs(model_name: str) -> dict:
    kwargs = {
        "convert_to_numpy": True,
        "normalize_embeddings": True,
        "show_progress_bar": False,
    }
    if "harrier" in model_name.lower():
        kwargs["prompt_name"] = "web_search_query"
    return kwargs


def _encode_texts(model: SentenceTransformer, texts: List[str], model_name: str):
    if _is_nemotron_vl_embed(model_name):
        if hasattr(model, "encode_query"):
            return model.encode_query(texts)
        if hasattr(model, "encode_queries"):
            return model.encode_queries(texts)

    return model.encode(
        texts,
        batch_size=len(texts),
        **_encode_kwargs(model_name),
    )


def encode_query(query: str, model_name: Optional[str] = None) -> np.ndarray:
    resolved = (model_name or DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
    model = load_model(resolved)
    with torch.no_grad():
        embeddings = _encode_texts(model, [query], resolved)
    if isinstance(embeddings, list):
        return normalize_fp32_embedding(embeddings[0])
    if getattr(embeddings, "ndim", 0) == 2:
        return normalize_fp32_embedding(embeddings[0])
    return normalize_fp32_embedding(embeddings)


def encode_queries(
    queries: List[str],
    model_name: Optional[str] = None,
) -> List[np.ndarray]:
    resolved = (model_name or DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME
    model = load_model(resolved)
    with torch.no_grad():
        embeddings = _encode_texts(model, queries, resolved)
    rows = embeddings if isinstance(embeddings, list) else embeddings
    return [normalize_fp32_embedding(row) for row in rows]
