"""
KMeans anomaly detector — the unsupervised member of the ensemble.

The idea: cluster benign-ish traffic, then flag anything that lands far from
its nearest centroid. It never sees labels, which is exactly why it's useful —
novel attack patterns the supervised models weren't trained on still show up
as distance outliers.
"""
import logging
from pathlib import Path

import joblib
import numpy as np
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

logger = logging.getLogger(__name__)


class KMeansAnomalyDetector:
    def __init__(self, config_path="configs/config.yaml"):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        km_cfg = cfg["kmeans"]
        train_cfg = cfg["training"]
        self.model = KMeans(
            n_clusters=km_cfg["n_clusters"],
            max_iter=km_cfg["max_iter"],
            n_init=km_cfg["n_init"],
            random_state=train_cfg["random_state"],
        )
        self.threshold = None

    def train(self, X_train, threshold_percentile=95.0):
        logger.info("fitting kmeans on %d samples...", len(X_train))
        self.model.fit(X_train)
        # the anomaly cutoff is data-driven: whatever distance the 95th
        # percentile of training points sits at becomes the line
        distances = self._distances_to_centroid(X_train)
        self.threshold = float(np.percentile(distances, threshold_percentile))
        logger.info("kmeans threshold (p%.0f): %.4f", threshold_percentile, self.threshold)

    def _distances_to_centroid(self, X):
        # distance from each sample to its own cluster's center
        labels = self.model.predict(X)
        centroids = self.model.cluster_centers_[labels]
        return np.linalg.norm(X - centroids, axis=1)

    def predict(self, X):
        if self.threshold is None:
            raise RuntimeError("Model not trained. Call train() first.")
        distances = self._distances_to_centroid(X)
        # 1 = anomalous (too far from any centroid), 0 = looks normal
        return (distances > self.threshold).astype(int)

    def anomaly_scores(self, X):
        return self._distances_to_centroid(X)

    def evaluate(self, X):
        # no labels here, so judge cluster quality instead: silhouette wants
        # a sample cap or it gets slow on big test sets
        labels = self.model.predict(X)
        metrics = {}
        if len(np.unique(labels)) > 1:
            metrics["silhouette_score"] = float(silhouette_score(X, labels, sample_size=min(5000, len(X))))
            metrics["davies_bouldin_score"] = float(davies_bouldin_score(X, labels))
        metrics["inertia"] = float(self.model.inertia_)
        logger.info("kmeans metrics: %s", metrics)
        return metrics

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # threshold travels with the model — one without the other is useless
        joblib.dump({"model": self.model, "threshold": self.threshold}, path)
        logger.info("saved kmeans model to %s", path)

    def load(self, path):
        data = joblib.load(path)
        self.model = data["model"]
        self.threshold = data["threshold"]
        logger.info("loaded kmeans model from %s", path)
