"""Öznitelik hazırlama: K-means iklim kümesi ve ColumnTransformer pipeline'ı."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

from src.config import CAT_COLS, N_CLUSTERS, NUM_COLS, RANDOM_STATE

RAIN, TEMP, PEST = "average_rain_fall_mm_per_year", "avg_temp", "pesticides_tonnes"
CLIMATE_COLS = [RAIN, TEMP]
SKEWED_COLS = [RAIN, PEST]  # sağa çarpık, log1p uygulanır
CLUSTER_COL = "iklim_kumesi"


def log_skewed(X: pd.DataFrame) -> pd.DataFrame:
    """Çarpık kolonlara (yağış, pestisit) log1p uygular; diğerlerine dokunmaz."""
    X = X.copy()
    for col in SKEWED_COLS:
        X[col] = np.log1p(X[col])
    return X


class ClimateClusterer(BaseEstimator, TransformerMixin):
    """Ülkeleri ortalama yağış ve sıcaklığa göre K-means ile kümeler, 'iklim_kumesi' kolonunu ekler.

    Sadece fit'e verilen veriyle (eğitim seti) öğrenir. Eğitimde görülmemiş bir ülke gelirse,
    o satırın kendi yağış/sıcaklık değerine en yakın küme merkezi atanır.
    """

    def __init__(self, n_clusters: int = N_CLUSTERS, random_state: int = RANDOM_STATE):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        means = X.groupby("Area")[CLIMATE_COLS].mean()
        self.scaler_ = StandardScaler().fit(means)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        labels = self.kmeans_.fit_predict(self.scaler_.transform(means))
        self.area_to_cluster_ = dict(zip(means.index, labels))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        known = X["Area"].map(self.area_to_cluster_)
        unknown = known.isna()
        if unknown.any():
            scaled = self.scaler_.transform(X.loc[unknown, CLIMATE_COLS])
            known.loc[unknown] = self.kmeans_.predict(scaled)
        X[CLUSTER_COL] = "K" + known.astype(int).astype(str)
        return X


def build_preprocessor(
    use_cluster: bool,
    poly_degree: int | None = None,
    scale: bool = True,
    n_clusters: int = N_CLUSTERS,
) -> Pipeline:
    """Kategorik: one-hot. Sayısal: log1p (çarpık kolonlar) → StandardScaler → (isteğe bağlı) polinom.

    scale=False sadece KNN'de ölçeklemenin etkisini göstermek için kullanılır.
    """
    num_steps = [("log", FunctionTransformer(log_skewed, feature_names_out="one-to-one"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    if poly_degree:
        num_steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))

    cat_cols = CAT_COLS + ([CLUSTER_COL] if use_cluster else [])
    columns = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ("num", Pipeline(num_steps), NUM_COLS),
    ])
    steps = [("cluster", ClimateClusterer(n_clusters=n_clusters))] if use_cluster else []
    return Pipeline(steps + [("columns", columns)])


def choose_k(df: pd.DataFrame, k_range=range(2, 11)) -> pd.DataFrame:
    """K-means için dirsek (inertia) ve silüet skorlarını k değerlerine göre hesaplar."""
    means = df.groupby("Area")[CLIMATE_COLS].mean()
    scaled = StandardScaler().fit_transform(means)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(scaled)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(scaled, labels)})
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])
