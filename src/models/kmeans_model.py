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
