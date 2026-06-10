"""Milvus vector DB visualization web server with Harrier dense search."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pymilvus import MilvusClient

from embedder import DEFAULT_MODEL_NAME, encode_query, get_loaded_model_name, load_model
from viz_service import (
    FID_FIELD,
    PK_FIELD,
    build_visualization,
    get_session,
    project_query_coords,
    rebuild_figure_with_highlight,
)

app = FastAPI(title="Milvus Vector Visualizer", version="1.0.0")

STATIC_DIR = Path(__file__).resolve().parent / "static"


class LoadRequest(BaseModel):
    host: str = "localhost"
    port: int = 19530
    token: str = "root:root"
    db_name: str = "default"
    collection_name: str = "harrier_pixie1_5"
    mode: Literal["2d", "3d"] = "2d"


class ModelLoadRequest(BaseModel):
    model_id: str = Field(default=DEFAULT_MODEL_NAME, min_length=1)


class SearchRequest(BaseModel):
    session_id: str
    query: str = Field(min_length=1)
    model_id: str = Field(default=DEFAULT_MODEL_NAME, min_length=1)
    mode: Literal["2d", "3d"] = "2d"
    limit: int = Field(default=1, ge=1, le=20)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/model")
def model_status():
    return {
        "default_model_id": DEFAULT_MODEL_NAME,
        "loaded_model_id": get_loaded_model_name(),
    }


@app.post("/api/model/load")
def load_embedding_model(req: ModelLoadRequest):
    model_id = req.model_id.strip()
    if not model_id:
        raise HTTPException(status_code=400, detail="model_id must not be empty.")
    try:
        load_model(model_id)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to load model '{model_id}': {exc}",
        ) from exc
    return {
        "model_id": model_id,
        "loaded_model_id": get_loaded_model_name(),
    }


@app.post("/api/load")
def load_collection(req: LoadRequest):
    uri = f"http://{req.host}:{req.port}"
    try:
        _, fig_json, meta = build_visualization(
            uri=uri,
            token=req.token,
            db_name=req.db_name,
            collection_name=req.collection_name,
            mode=req.mode,
        )
        return {"figure": fig_json, "meta": meta}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/search")
def search(req: SearchRequest):
    try:
        session = get_session(req.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    model_id = req.model_id.strip() or DEFAULT_MODEL_NAME
    try:
        q_dense = encode_query(query, model_name=model_id)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Embedding failed with model '{model_id}': {exc}",
        ) from exc

    client_kwargs = {"uri": session.milvus_uri}
    if session.milvus_token:
        client_kwargs["token"] = session.milvus_token
    if session.db_name:
        client_kwargs["db_name"] = session.db_name

    client = MilvusClient(**client_kwargs)
    client.load_collection(collection_name=session.collection_name)

    try:
        raw = client.search(
            collection_name=session.collection_name,
            data=[q_dense.tolist()],
            anns_field="densevec",
            limit=req.limit,
            output_fields=[PK_FIELD, FID_FIELD, "content"],
            search_params={"metric_type": "COSINE", "params": {}},
            consistency_level="Strong",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Milvus search failed: {exc}") from exc

    if not raw or not raw[0]:
        raise HTTPException(status_code=404, detail="No search results.")

    hit = raw[0][0]
    entity = hit.get("entity") or {}
    pk = entity.get(PK_FIELD)
    if pk is None:
        pk = hit.get("id")

    fid = entity.get(FID_FIELD, "")
    score = hit.get("distance")
    if score is None:
        score = hit.get("score", 0.0)

    try:
        coords = project_query_coords(session, q_dense, req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    highlight = {
        **coords,
        "pk": _json_scalar(pk),
        "fid": str(fid),
        "score": float(score),
        "query": query,
        "label": "Query embedding",
        "content_preview": _preview(entity.get("content")),
    }

    figure = rebuild_figure_with_highlight(req.session_id, req.mode, highlight)
    return {
        "figure": figure,
        "result": highlight,
        "dense_dim": len(q_dense),
        "model_id": model_id,
    }


def _json_scalar(value):
    if hasattr(value, "item"):
        return value.item()
    return value


def _preview(content: Optional[str], max_len: int = 200) -> str:
    if not content:
        return ""
    text = str(content).replace("\r", " ").replace("\n", " ")
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main():
    parser = argparse.ArgumentParser(description="Milvus vector visualization web server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run("app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
