"""Loads artifacts once and runs preprocessing (scaler + PCA) and the model together.

Artifact directory layout (produced by scripts/train_demo.py::save_artifacts):
    preprocess.joblib  sklearn Pipeline: StandardScaler -> PCA(n_components)
    model.pt           SAMTLNet state_dict
    metadata.json      bands, components, class names, density scaling, drift reference, metrics
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch

from .model import SAMTLNet


class Predictor:
    def __init__(self, artifact_dir: str | Path, top_k: int = 5):
        artifact_dir = Path(artifact_dir)
        self.meta = json.loads((artifact_dir / "metadata.json").read_text())
        self.preprocess = joblib.load(artifact_dir / "preprocess.joblib")

        self.n_bands: int = self.meta["n_bands"]
        self.class_names: list[str] = self.meta["class_names"]
        self.density_mean: float = self.meta["density_mean"]
        self.density_std: float = self.meta["density_std"]
        self.version: str = self.meta["model_version"]
        self.top_k = top_k

        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.model = SAMTLNet(n_features=self.meta["n_components"], n_classes=len(self.class_names),
                              **self.meta.get("model_kwargs", {}))
        state = torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def features(self, spectra: np.ndarray) -> np.ndarray:
        return self.preprocess.transform(spectra).astype(np.float32)

    @torch.inference_mode()
    def predict(self, spectra: np.ndarray) -> tuple[list[dict], np.ndarray]:
        """Returns (predictions, pca_features). spectra shape: (n, n_bands)."""
        if spectra.ndim != 2 or spectra.shape[1] != self.n_bands:
            raise ValueError(f"expected spectra with {self.n_bands} bands, got shape {spectra.shape}")

        feats = self.features(spectra)
        logits, density_norm, attn = self.model(torch.from_numpy(feats))
        probs = torch.softmax(logits, dim=-1).numpy()
        density = density_norm.numpy() * self.density_std + self.density_mean
        attn = attn.numpy()

        results = []
        for p, d, a in zip(probs, density, attn):
            idx = int(p.argmax())
            top = np.argsort(a)[::-1][: self.top_k]
            results.append({
                "wood_class": self.class_names[idx],
                "confidence": round(float(p[idx]), 4),
                "class_probabilities": {c: round(float(v), 4) for c, v in zip(self.class_names, p)},
                "density_kg_m3": round(float(d), 2),
                "top_attention_components": [{"component": int(i), "weight": round(float(a[i]), 4)} for i in top],
            })
        return results, feats
