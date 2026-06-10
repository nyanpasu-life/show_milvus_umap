# pip install pymilvus pandas numpy scikit-learn umap-learn plotly

from pymilvus import MilvusClient
import numpy as np
import pandas as pd
import plotly.express as px
import re

from sklearn.decomposition import PCA
import umap


# =========================
# 1. 설정
# =========================
MILVUS_URI = "http://localhost:19530"
COLLECTION_NAME = "harrier_pixie1_5"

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

DRAW_2D = True
DRAW_3D = True


# =========================
# 2. fid에서 문서 ID 추출
# =========================
def make_doc_id(fid: str) -> str:
    """
    dddd/xxx_xxx_xxx_1   -> dddd/xxx_xxx_xxx
    dddd/xxx_xxx_xxx_200 -> dddd/xxx_xxx_xxx

    즉, 마지막 '_숫자' 부분을 페이지 번호로 보고 제거합니다.
    """
    fid = str(fid)
    return re.sub(r"_\d+$", "", fid)


# =========================
# 3. MilvusClient 연결
# =========================
client = MilvusClient(uri=MILVUS_URI)


# =========================
# 4. 모든 데이터 가져오기
# =========================
rows = []

iterator = client.query_iterator(
    collection_name=COLLECTION_NAME,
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

print(f"Loaded rows: {len(rows):,}")


# =========================
# 5. DataFrame 생성
# =========================
df = pd.DataFrame(rows)
df = df.dropna(subset=[FID_FIELD, VECTOR_FIELD]).reset_index(drop=True)

df[DOC_ID_FIELD] = df[FID_FIELD].apply(make_doc_id)

X = np.vstack(df[VECTOR_FIELD].to_numpy()).astype(np.float32)

print("Original vector shape:", X.shape)
print("Unique fid count:", df[FID_FIELD].nunique())
print("Unique doc_id count:", df[DOC_ID_FIELD].nunique())


# =========================
# 6. PCA로 먼저 100차원 축소
# =========================
pca_dim = min(PCA_N_COMPONENTS, X.shape[1], X.shape[0] - 1)

print(f"Running PCA: {X.shape[1]}D -> {pca_dim}D")

pca = PCA(
    n_components=pca_dim,
    random_state=RANDOM_STATE,
)

X_pca = pca.fit_transform(X)

explained = pca.explained_variance_ratio_.sum()
print(f"PCA output shape: {X_pca.shape}")
print(f"PCA explained variance ratio sum: {explained:.4f}")


# =========================
# 7. UMAP 2D
# =========================
if DRAW_2D:
    print("Running UMAP 2D...")

    reducer_2d = umap.UMAP(
        n_components=2,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
    )

    X_umap_2d = reducer_2d.fit_transform(X_pca)

    df["umap_x"] = X_umap_2d[:, 0]
    df["umap_y"] = X_umap_2d[:, 1]


# =========================
# 8. UMAP 3D
# =========================
if DRAW_3D:
    print("Running UMAP 3D...")

    reducer_3d = umap.UMAP(
        n_components=3,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
    )

    X_umap_3d = reducer_3d.fit_transform(X_pca)

    df["umap_x_3d"] = X_umap_3d[:, 0]
    df["umap_y_3d"] = X_umap_3d[:, 1]
    df["umap_z_3d"] = X_umap_3d[:, 2]


# =========================
# 9. doc_id 기준 색상 코드 생성
# =========================
doc_codes, doc_uniques = pd.factorize(df[DOC_ID_FIELD])
df["doc_code"] = doc_codes

print("Visualization target rows:", len(df))
print("Number of document groups:", len(doc_uniques))


# =========================
# 10. 2D 시각화
# =========================
if DRAW_2D:
    fig_2d = px.scatter(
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
        title=f"{COLLECTION_NAME} | PCA {pca_dim}D → UMAP 2D | colored by document",
        opacity=0.75,
        labels={
            "umap_x": "UMAP 1",
            "umap_y": "UMAP 2",
            "color": DOC_ID_FIELD,
        },
    )

    fig_2d.update_traces(marker=dict(size=2))
    fig_2d.update_layout(
        legend_title_text=DOC_ID_FIELD,
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig_2d.show()


# =========================
# 11. 3D 시각화
# =========================
if DRAW_3D:
    fig_3d = px.scatter_3d(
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
        title=f"{COLLECTION_NAME} | PCA {pca_dim}D → UMAP 3D | colored by document",
        opacity=0.75,
        labels={
            "umap_x_3d": "UMAP 1",
            "umap_y_3d": "UMAP 2",
            "umap_z_3d": "UMAP 3",
            "color": DOC_ID_FIELD,
        },
    )

    fig_3d.update_traces(marker=dict(size=1.5))
    fig_3d.update_layout(
        legend_title_text=DOC_ID_FIELD,
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig_3d.show()