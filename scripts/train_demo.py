"""Train SA-MTLNet and export deployable artifacts.

Two modes:
  python scripts/train_demo.py                       # SYNTHETIC demo data (for testing the API only)
  python scripts/train_demo.py --data real.csv       # your real dataset

Real CSV format: 512 spectral columns (any names) + `label` (wood class) + `density` (kg/m^3).

Important: the scaler and PCA are fitted on the TRAINING split only, so no test information
leaks into preprocessing.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.model import SAMTLNet  # noqa: E402

N_BANDS = 512
N_COMPONENTS = 80


def synthetic_dataset(n_per_class: int = 300, seed: int = 0):
    """Fake terahertz spectra: each species has its own absorption peaks; density scales amplitude."""
    rng = np.random.default_rng(seed)
    classes = ["pine", "oak", "teak", "birch", "mahogany"]
    base_density = {"pine": 510, "oak": 750, "teak": 650, "birch": 670, "mahogany": 590}
    f = np.linspace(0, 1, N_BANDS)
    # species "fingerprints" are fixed; only sample noise depends on the seed
    all_centers = np.random.default_rng(42).uniform(0.1, 0.9, size=(len(classes), 3))
    X, y, d = [], [], []
    for ci, c in enumerate(classes):
        centers = all_centers[ci]
        for _ in range(n_per_class):
            dens = base_density[c] + rng.normal(0, 40)
            amp = dens / 600
            spec = np.exp(-2 * f) * amp
            for k, mu in enumerate(centers):
                spec -= 0.15 * amp * np.exp(-((f - mu - rng.normal(0, 0.01)) ** 2) / (2 * (0.02 + 0.01 * k) ** 2))
            spec += rng.normal(0, 0.02, N_BANDS)
            X.append(spec); y.append(ci); d.append(dens)
    return np.array(X), np.array(y), np.array(d, dtype=np.float64), classes


def load_csv(path: str):
    import pandas as pd
    df = pd.read_csv(path)
    classes = sorted(df["label"].astype(str).unique())
    y = df["label"].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
    d = df["density"].to_numpy(dtype=np.float64)
    X = df.drop(columns=["label", "density"]).to_numpy(dtype=np.float64)
    return X, y, d, classes


def train(X, y, d, classes, epochs: int, lam: float, seed: int = 0):
    torch.manual_seed(seed)
    Xtr, Xte, ytr, yte, dtr, dte = train_test_split(X, y, d, test_size=0.2, stratify=y, random_state=seed)

    n_comp = min(N_COMPONENTS, Xtr.shape[0], Xtr.shape[1])
    preprocess = Pipeline([("scaler", StandardScaler()), ("pca", PCA(n_components=n_comp, random_state=seed))])
    Ftr = preprocess.fit_transform(Xtr).astype(np.float32)
    Fte = preprocess.transform(Xte).astype(np.float32)

    d_mean, d_std = float(dtr.mean()), float(dtr.std())
    model = SAMTLNet(n_features=n_comp, n_classes=len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()

    Xt, yt = torch.from_numpy(Ftr), torch.from_numpy(ytr).long()
    dt = torch.from_numpy(((dtr - d_mean) / d_std).astype(np.float32))
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 64):
            b = perm[i:i + 64]
            if len(b) < 2:
                continue
            logits, dens, _ = model(Xt[b])
            loss = ce(logits, yt[b]) + lam * mse(dens, dt[b])  # multi-task loss
            opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        logits, dens, _ = model(torch.from_numpy(Fte))
    acc = accuracy_score(yte, logits.argmax(-1).numpy())
    r2 = r2_score(dte, dens.numpy() * d_std + d_mean)
    print(f"test accuracy={acc:.4f}  density R2={r2:.4f}")

    meta = {
        "n_bands": int(X.shape[1]),
        "n_components": int(n_comp),
        "class_names": classes,
        "density_mean": d_mean,
        "density_std": d_std,
        "explained_variance": round(float(preprocess.named_steps["pca"].explained_variance_ratio_.sum()), 4),
        "metrics": {"test_accuracy": round(acc, 4), "test_density_r2": round(r2, 4),
                    "n_train": int(len(Xtr)), "n_test": int(len(Xte))},
        "feature_reference": {"mean": Ftr.mean(0).tolist(), "std": Ftr.std(0).tolist()},
    }
    return preprocess, model, meta


def save_artifacts(out_dir: Path, preprocess, model, meta: dict, version: str, trained_on: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocess, out_dir / "preprocess.joblib")
    torch.save(model.state_dict(), out_dir / "model.pt")
    meta = {**meta, "model_version": version, "trained_on": trained_on,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"artifacts written to {out_dir.resolve()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV with spectral columns + label + density")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "artifacts"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the density loss")
    ap.add_argument("--version", default=None)
    args = ap.parse_args()

    if args.data:
        X, y, d, classes = load_csv(args.data)
        source = f"real:{Path(args.data).name}"
    else:
        X, y, d, classes = synthetic_dataset()
        source = "synthetic-demo"
    preprocess, model, meta = train(X, y, d, classes, args.epochs, args.lam)
    version = args.version or ("demo-0.1" if source == "synthetic-demo" else "1.0.0")
    save_artifacts(Path(args.out), preprocess, model, meta, version, source)


if __name__ == "__main__":
    main()
