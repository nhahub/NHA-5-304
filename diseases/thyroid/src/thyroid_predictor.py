"""Load the saved thyroid model bundle and score patients. Used by the API.

The bundle only contains plain scikit-learn objects, so loading needs no custom classes,
but it must be loaded with the scikit-learn version recorded in results/metadata.json.
"""
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit


class ThyroidPredictor:
    def __init__(self, path):
        self.b = joblib.load(path)

    @property
    def feature_order(self):
        return list(self.b["feature_order"])

    def predict(self, record):
        """record: dict for one patient, or a DataFrame for several. Inputs are NORMALISED values (UCI ann-thyroid scale)."""
        df_ = pd.DataFrame([record]) if isinstance(record, dict) else record.copy()
        missing = [c for c in self.b["feature_order"] if c not in df_.columns]
        if missing:
            raise ValueError(f"missing inputs: {missing}")
        df_ = df_[self.b["feature_order"]].astype("float64")
        probs = {n: m.predict_proba(df_)[:, 1] for n, m in self.b["models"].items()}
        if self.b["final_kind"] == "single":
            p = probs[self.b["final_model"]]
        elif self.b["stacker"] is not None:
            z = np.column_stack([logit(np.clip(probs[n], 1e-6, 1 - 1e-6)) for n in self.b["model_names"]])
            p = self.b["stacker"].predict_proba(z)[:, 1]
        elif self.b["fusion"] == "vote top 3":
            p = np.mean([probs[n] for n in self.b["top3"]], axis=0)
        elif str(self.b["fusion"]).startswith("weighted"):
            p = sum(self.b["pr_weights"][n] * probs[n] for n in self.b["model_names"])
        else:
            p = np.mean([probs[n] for n in self.b["model_names"]], axis=0)
        notes = []
        for c, (lo, hi) in self.b["training_ranges"].items():
            if c in df_.columns and ((df_[c] < lo) | (df_[c] > hi)).any():
                notes.append(f"{c} outside the training range [{lo:.4g}, {hi:.4g}]")
        res = [{"risk_score": float(s), "elevated_risk_screening": bool(s >= self.b["threshold"]),
                "threshold_used": self.b["threshold"]} for s in p]
        if len(res) == 1:
            return {**res[0], "notes": notes, "disclaimer": self.b["disclaimer"]}
        return res