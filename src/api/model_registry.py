"""
Model registry — load every trained model once at startup, hand out
references to the route handlers after that.

It's a singleton on purpose: the models are big, and reloading them per
request (or per worker thread) would be a great way to run out of memory.
"""
import logging
import os
from pathlib import Path
from typing import Optional

import joblib

logger = logging.getLogger(__name__)

CONFIG_PATH = os.getenv("CONFIG_PATH", "configs/config.yaml")
MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))


class ModelRegistry:
    _instance: Optional["ModelRegistry"] = None

    def __new__(cls) -> "ModelRegistry":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        # __init__ runs on every ModelRegistry() call even for a singleton,
        # so guard against wiping already-loaded models.
        if self._initialized:
            return
        self.rf = None
        self.kmeans = None
        self.ann = None
        self.cnn_lstm = None
        self.ensemble = None
        self.drift_detector = None
        self.class_names: list[str] = []
        self.feature_names: list[str] = []
        self.feature_count: Optional[int] = None
        self._initialized = True

    def load_all(self) -> None:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))

        from models.ann_model import ANNModel
        from models.cnn_lstm_model import CNNLSTMModel
        from models.kmeans_model import KMeansAnomalyDetector
        from models.random_forest_model import RandomForestModel

        # every model loads independently — a missing or corrupt artifact just
        # logs a warning instead of taking the whole API down. the /info
        # endpoint tells clients what actually made it.

        rf_path = MODELS_DIR / "random_forest.joblib"
        if rf_path.exists():
            try:
                self.rf = RandomForestModel(CONFIG_PATH)
                self.rf.load(str(rf_path))
                logger.info("loaded random forest")
            except Exception as e:
                logger.warning("could not load RF: %s", e)

        km_path = MODELS_DIR / "kmeans.joblib"
        if km_path.exists():
            try:
                self.kmeans = KMeansAnomalyDetector(CONFIG_PATH)
                self.kmeans.load(str(km_path))
                logger.info("loaded kmeans")
            except Exception as e:
                logger.warning("could not load KMeans: %s", e)

        ann_path = MODELS_DIR / "ann_model"
        if ann_path.exists():
            try:
                self.ann = ANNModel(CONFIG_PATH)
                self.ann.load(str(ann_path))
                logger.info("loaded ANN")
            except Exception as e:
                logger.warning("could not load ANN: %s", e)

        cl_path = MODELS_DIR / "cnn_lstm_model"
        if cl_path.exists():
            try:
                self.cnn_lstm = CNNLSTMModel(CONFIG_PATH)
                self.cnn_lstm.load(str(cl_path))
                logger.info("loaded CNN-LSTM")
            except Exception as e:
                logger.warning("could not load CNN-LSTM: %s", e)

        # metadata saved at training time: class names, feature names/count
        meta_path = MODELS_DIR / "metadata.joblib"
        if meta_path.exists():
            meta = joblib.load(str(meta_path))
            self.class_names = meta.get("class_names", [])
            self.feature_count = meta.get("feature_count")
            self.feature_names = meta.get("feature_names", [f"feature_{i}" for i in range(self.feature_count or 0)])

        # the ensemble only makes sense once at least one model is up
        if any([self.rf, self.ann, self.kmeans, self.cnn_lstm]):
            try:
                from models.ensemble import EnsemblePredictor
                self.ensemble = EnsemblePredictor(self)
                logger.info("ensemble predictor ready")
            except Exception as e:
                logger.warning("could not init ensemble: %s", e)

        drift_path = MODELS_DIR / "drift_detector.joblib"
        if drift_path.exists():
            try:
                from utils.drift_detector import DriftDetector
                self.drift_detector = DriftDetector(self.feature_names or None)
                self.drift_detector.load(str(drift_path))
                logger.info("loaded drift detector")
            except Exception as e:
                logger.warning("could not load DriftDetector: %s", e)

    @property
    def loaded_models(self) -> dict[str, bool]:
        return {
            "random_forest": self.rf is not None,
            "kmeans": self.kmeans is not None,
            "ann": self.ann is not None,
            "cnn_lstm": self.cnn_lstm is not None,
            "ensemble": self.ensemble is not None,
        }

    def get_model(self, model_type: str):
        mapping = {
            "rf": self.rf,
            "kmeans": self.kmeans,
            "ann": self.ann,
            "cnn_lstm": self.cnn_lstm,
            "ensemble": self.ensemble,
        }
        model = mapping.get(model_type)
        if model is None:
            raise ValueError(f"Model '{model_type}' is not loaded. Train it first.")
        return model


registry = ModelRegistry()
