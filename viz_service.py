"""Milvus collection load + PCA/UMAP visualization for 2D/3D scatter plots."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.io import to_json
from pymilvus import MilvusClient
from sklearn.decomposition import PCA
import umap

PK_FIELD = "pk"
FID_FIELD = "fid"
VECTOR_FIELD = "densevec"
DOC_ID_FIELD = "doc_id"

BATCH_SIZE = 1000
PCA_N_COMPONENTS = 100
RANDOM_STATE = 42
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_METRIC = "cosine"


def make_doc_id(fid: str) -> str:
    return re.sub(r"_\d+$", "", str(fid))


def _normalize_pk(pk: Any) -> Any:
    if hasattr(pk, "item"):
        return pk.item()
    return pk


@dataclass
class VizSession:
    session_id: str
    collection_name: str
    milvus_uri: str
    milvus_token: str
    db_name: str
    df: pd.DataFrame
    pca: PCA
    reducer_2d: Optional[umap.UMAP] = None
    reducer_3d: Optional[umap.UMAP] = None
    pca_dim: int = 0
    pk_to_idx: Dict[Any, int] = field(default_factory=dict)


_sessions: Dict[str, VizSession] = {}


def get_session(session_id: str) -> VizSession:
    if session_id not in _sessions:
        raise KeyError(f"Unknown session: {session_id}")
    return _sessions[session_id]


def _connect_client(uri: str, token: str, db_name: str) -> MilvusClient:
    kwargs: Dict[str, Any] = {"uri": uri}
    if token:
        kwargs["token"] = token
    if db_name:
        kwargs["db_name"] = db_name
    client = MilvusClient(**kwargs)
    return client


def load_collection_rows(
    client: MilvusClient,
    collection_name: str,
) -> pd.DataFrame:
    client.load_collection(collection_name=collection_name)

    rows: List[dict] = []
    iterator = client.query_iterator(
        collection_name=collection_name,
        batch_size=BATCH_SIZE,
        filter="",
        output_fields=[PK_FIELD, FID_FIELD, VECTOR_FIELD],
    )
    while True:
        batch = iterator.next()
        if not batch:
            iterator.close()
            break
        rows.extend(batch)

    df = pd.DataFrame(rows)
    df = df.dropna(subset=[FID_FIELD, VECTOR_FIELD]).reset_index(drop=True)
    df[DOC_ID_FIELD] = df[FID_FIELD].apply(make_doc_id)
    return df


def compute_embeddings(df: pd.DataFrame) -> tuple[np.ndarray, PCA, int]:
    X = np.vstack(df[VECTOR_FIELD].to_numpy()).astype(np.float32)
    pca_dim = min(PCA_N_COMPONENTS, X.shape[1], max(X.shape[0] - 1, 1))
    pca = PCA(n_components=pca_dim, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    return X_pca, pca, pca_dim


def run_umap_2d(X_pca: np.ndarray) -> tuple[np.ndarray, umap.UMAP]:
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
    )
    coords = reducer.fit_transform(X_pca)
    return coords, reducer


def run_umap_3d(X_pca: np.ndarray) -> tuple[np.ndarray, umap.UMAP]:
    reducer = umap.UMAP(
        n_components=3,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
    )
    coords = reducer.fit_transform(X_pca)
    return coords, reducer


def build_visualization(
    *,
    uri: str,
    token: str,
    db_name: str,
    collection_name: str,
    mode: Literal["2d", "3d"],
) -> tuple[str, dict, dict]:
    client = _connect_client(uri, token, db_name)
    if not client.has_collection(collection_name=collection_name):
        raise ValueError(f"Collection not found: {collection_name}")

    df = load_collection_rows(client, collection_name)
    if df.empty:
        raise ValueError("Collection has no rows with fid and densevec.")

    X_pca, pca, pca_dim = compute_embeddings(df)

    session_id = str(uuid.uuid4())
    reducer_2d: Optional[umap.UMAP] = None
    reducer_3d: Optional[umap.UMAP] = None

    if mode == "2d":
        coords, reducer_2d = run_umap_2d(X_pca)
        df["umap_x"] = coords[:, 0]
        df["umap_y"] = coords[:, 1]
    else:
        coords, reducer_3d = run_umap_3d(X_pca)
        df["umap_x_3d"] = coords[:, 0]
        df["umap_y_3d"] = coords[:, 1]
        df["umap_z_3d"] = coords[:, 2]

    pk_to_idx = {_normalize_pk(row[PK_FIELD]): i for i, row in df.iterrows()}

    session = VizSession(
        session_id=session_id,
        collection_name=collection_name,
        milvus_uri=uri,
        milvus_token=token,
        db_name=db_name,
        df=df,
        pca=pca,
        reducer_2d=reducer_2d,
        reducer_3d=reducer_3d,
        pca_dim=pca_dim,
        pk_to_idx=pk_to_idx,
    )
    _sessions[session_id] = session

    fig_json = _build_figure_json(session, mode)
    meta = {
        "session_id": session_id,
        "row_count": len(df),
        "unique_fid_count": int(df[FID_FIELD].nunique()),
        "unique_doc_id_count": int(df[DOC_ID_FIELD].nunique()),
        "pca_dim": pca_dim,
        "mode": mode,
        "collection_name": collection_name,
    }
    return session_id, fig_json, meta


def _build_figure_json(session: VizSession, mode: Literal["2d", "3d"], highlight: Optional[dict] = None) -> dict:
    df = session.df
    title_suffix = f"PCA {session.pca_dim}D → UMAP {mode.upper()}"

    if mode == "2d":
        fig = px.scatter(
            df,
            x="umap_x",
            y="umap_y",
            color=df[DOC_ID_FIELD].astype(str),
            hover_data={
                DOC_ID_FIELD: True,
                FID_FIELD: True,
                PK_FIELD: True,
                "umap_x": ":.3f",
                "umap_y": ":.3f",
            },
            title=f"{session.collection_name} | {title_suffix} | colored by document",
            opacity=0.75,
            labels={"umap_x": "UMAP 1", "umap_y": "UMAP 2", "color": DOC_ID_FIELD},
        )
        fig.update_traces(marker=dict(size=9), selector=dict(mode="markers"))
    else:
        fig = px.scatter_3d(
            df,
            x="umap_x_3d",
            y="umap_y_3d",
            z="umap_z_3d",
            color=df[DOC_ID_FIELD].astype(str),
            hover_data={
                DOC_ID_FIELD: True,
                FID_FIELD: True,
                PK_FIELD: True,
                "umap_x_3d": ":.3f",
                "umap_y_3d": ":.3f",
                "umap_z_3d": ":.3f",
            },
            title=f"{session.collection_name} | {title_suffix} | colored by document",
            opacity=0.75,
            labels={
                "umap_x_3d": "UMAP 1",
                "umap_y_3d": "UMAP 2",
                "umap_z_3d": "UMAP 3",
                "color": DOC_ID_FIELD,
            },
        )
        fig.update_traces(marker=dict(size=6), selector=dict(mode="markers"))

    fig.update_layout(
        legend_title_text=DOC_ID_FIELD,
        hoverlabel=dict(bgcolor="white", font_size=12),
        margin=dict(l=20, r=20, t=60, b=20),
    )

    if highlight:
        _add_highlight_trace(fig, mode, highlight)

    return json.loads(to_json(fig, validate=False))


QUERY_MARKER = "__query_embedding__"
HIGHLIGHT_INNER_SIZE_2D = 24
HIGHLIGHT_RING_SIZE_2D = 42
HIGHLIGHT_INNER_SIZE_3D = 16
HIGHLIGHT_RING_SIZE_3D = 28


def _hover_text(highlight: dict) -> str:
    label = highlight.get("label", "Query embedding")
    lines = [
        f"<b>{label}</b>",
        f"query: {highlight.get('query', '')}",
    ]
    fid = highlight.get("fid")
    if fid:
        lines.append(f"top hit fid: {fid}")
    score = highlight.get("score")
    if score is not None:
        lines.append(f"top hit score: {float(score):.4f}")
    return "<br>".join(lines) + "<extra></extra>"


def _add_highlight_trace(
    fig: go.Figure,
    mode: Literal["2d", "3d"],
    highlight: dict,
) -> None:
    x, y = highlight["x"], highlight["y"]
    hover = _hover_text(highlight)
    inner_size = HIGHLIGHT_INNER_SIZE_2D if mode == "2d" else HIGHLIGHT_INNER_SIZE_3D
    ring_size = HIGHLIGHT_RING_SIZE_2D if mode == "2d" else HIGHLIGHT_RING_SIZE_3D

    if mode == "2d":
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers",
                name="쿼리 임베딩",
                legendgroup="query",
                legendrank=0,
                showlegend=True,
                marker=dict(
                    size=ring_size,
                    color="rgba(255, 45, 85, 0.25)",
                    line=dict(color="rgba(255, 45, 85, 0.85)", width=3),
                    symbol="circle",
                ),
                meta=QUERY_MARKER,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers",
                name="쿼리 임베딩",
                legendgroup="query",
                legendrank=0,
                showlegend=False,
                marker=dict(
                    size=inner_size,
                    color="#FFD60A",
                    line=dict(color="#FF2D55", width=3),
                    symbol="star",
                ),
                meta=QUERY_MARKER,
                hovertemplate=hover,
            )
        )
        return

    z = highlight["z"]
    fig.add_trace(
        go.Scatter3d(
            x=[x],
            y=[y],
            z=[z],
            mode="markers",
            name="쿼리 임베딩",
            legendgroup="query",
            legendrank=0,
            showlegend=True,
            marker=dict(
                size=ring_size,
                color="rgba(255, 45, 85, 0.35)",
                line=dict(color="rgba(255, 45, 85, 0.9)", width=4),
                symbol="circle",
            ),
            meta=QUERY_MARKER,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[x],
            y=[y],
            z=[z],
            mode="markers",
            name="쿼리 임베딩",
            legendgroup="query",
            legendrank=0,
            showlegend=False,
            marker=dict(
                size=inner_size,
                color="#FFD60A",
                line=dict(color="#FF2D55", width=3),
                symbol="diamond",
            ),
            meta=QUERY_MARKER,
            hovertemplate=hover,
        )
    )


def project_query_coords(
    session: VizSession,
    query_vector: np.ndarray,
    mode: Literal["2d", "3d"],
) -> dict:
    """Project an embedded query through the session's fitted PCA → UMAP pipeline."""
    x = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
    expected_dim = session.pca.n_features_in_
    if x.shape[1] != expected_dim:
        raise ValueError(
            f"Query embedding dim {x.shape[1]} does not match collection dim {expected_dim}."
        )

    x_pca = session.pca.transform(x)

    if mode == "2d":
        if session.reducer_2d is None:
            raise ValueError("2D UMAP reducer is not available for this session.")
        coords = session.reducer_2d.transform(x_pca)[0]
        return {"x": float(coords[0]), "y": float(coords[1])}

    if session.reducer_3d is None:
        raise ValueError("3D UMAP reducer is not available for this session.")
    coords = session.reducer_3d.transform(x_pca)[0]
    return {
        "x": float(coords[0]),
        "y": float(coords[1]),
        "z": float(coords[2]),
    }


def rebuild_figure_with_highlight(
    session_id: str,
    mode: Literal["2d", "3d"],
    highlight: dict,
) -> dict:
    session = get_session(session_id)
    return _build_figure_json(session, mode, highlight=highlight)
