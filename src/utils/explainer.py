"""
SHAP explanations for the Random Forest.

A bare "ATTACK" label isn't much use to whoever's on call — this wraps
shap's TreeExplainer so the API can also say *which* features pushed the
decision, globally and per flow.
"""
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class SHAPExplainer:
    def __init__(self, rf_model, feature_names: list[str]):
        self.rf_model = rf_model
        self.feature_names = feature_names
        self._explainer = None  # built lazily on first explain() call

    def _build(self, X_background: np.ndarray) -> None:
        # shap is heavy and optional, so it stays out of module import time.
        # TreeExplainer is exact for forests — no background sampling tricks needed.
        try:
            import shap
            self._explainer = shap.TreeExplainer(self.rf_model.model)
            logger.info("SHAP TreeExplainer initialized")
        except ImportError:
            raise RuntimeError("shap not installed. Run: pip install shap")

    def explain(self, X: np.ndarray, X_background: Optional[np.ndarray] = None) -> dict:
        if self._explainer is None:
            bg = X_background if X_background is not None else X[:100]
            self._build(bg)

        shap_values = self._explainer.shap_values(X)

        # shap's return shape moved around between versions — sometimes a list
        # with one array per class, sometimes a single array. when it's a list
        # we want the attack class.
        if isinstance(shap_values, list):
            values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            values = shap_values

        # global view: mean |shap| per feature across the whole batch
        mean_abs = np.abs(values).mean(axis=0)
        ranked = sorted(zip(self.feature_names, mean_abs.tolist()), key=lambda x: x[1], reverse=True)

        # per-flow view: the 5 features that moved this particular prediction most
        per_sample = []
        for row in values:
            top = sorted(zip(self.feature_names, row.tolist()), key=lambda x: abs(x[1]), reverse=True)[:5]
            per_sample.append({feat: round(val, 6) for feat, val in top})

        return {
            "global_importance": {feat: round(val, 6) for feat, val in ranked[:20]},
            "per_sample_top5": per_sample,
        }

    def explain_single(self, x: np.ndarray) -> dict:
        # convenience for the /explain endpoint — one flow in, top-5 out
        result = self.explain(x.reshape(1, -1))
        return result["per_sample_top5"][0]

    def plot_summary(self, X: np.ndarray, save_path: Optional[str] = None) -> None:
        import shap
        import matplotlib.pyplot as plt

        if self._explainer is None:
            self._build(X)

        shap_values = self._explainer.shap_values(X)
        values = shap_values[1] if isinstance(shap_values, list) and len(shap_values) > 1 else shap_values

        shap.summary_plot(values, X, feature_names=self.feature_names, show=False)
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("SHAP summary plot saved to %s", save_path)
        plt.show()
