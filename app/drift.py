"""Basic drift monitoring on the PCA feature space.

Keeps a rolling window of recent inputs and compares each component's mean against the
training reference using a z-score of the mean (shift / standard error). Also tracks the
predicted-class distribution so a sudden skew is visible.
"""
from __future__ import annotations

import threading
from collections import Counter, deque

import numpy as np


class DriftMonitor:
    def __init__(self, ref_mean: np.ndarray, ref_std: np.ndarray, window: int = 500,
                 z_threshold: float = 4.0, min_samples: int = 30):
        self.ref_mean = np.asarray(ref_mean, dtype=np.float64)
        self.ref_std = np.maximum(np.asarray(ref_std, dtype=np.float64), 1e-8)
        self.window: deque[np.ndarray] = deque(maxlen=window)
        self.classes: deque[str] = deque(maxlen=window)
        self.z_threshold = z_threshold
        self.min_samples = min_samples
        self.total_requests = 0
        self._lock = threading.Lock()

    def update(self, features: np.ndarray, predicted: list[str]) -> None:
        with self._lock:
            for row in np.atleast_2d(features):
                self.window.append(row)
            self.classes.extend(predicted)
            self.total_requests += len(predicted)

    def report(self) -> dict:
        with self._lock:
            n = len(self.window)
            class_counts = dict(Counter(self.classes))
            if n < self.min_samples:
                return {"status": "insufficient_data", "window_size": n,
                        "min_samples": self.min_samples, "total_requests": self.total_requests,
                        "predicted_class_counts": class_counts}
            data = np.stack(self.window)

        cur_mean = data.mean(axis=0)
        z = np.abs(cur_mean - self.ref_mean) / (self.ref_std / np.sqrt(n))
        drifted = np.where(z > self.z_threshold)[0]
        top = np.argsort(z)[::-1][:5]
        return {
            "status": "drift_detected" if len(drifted) else "ok",
            "window_size": n,
            "total_requests": self.total_requests,
            "z_threshold": self.z_threshold,
            "drifted_components": drifted.tolist(),
            "drifted_fraction": round(len(drifted) / len(z), 4),
            "top_shifted_components": [{"component": int(i), "z": round(float(z[i]), 2)} for i in top],
            "predicted_class_counts": class_counts,
        }
