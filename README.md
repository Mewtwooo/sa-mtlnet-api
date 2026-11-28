
# SA-MTLNet Inference API

A FastAPI service that serves **SA-MTLNet**, a spectral-attention multi-task network. It takes a raw
512-band terahertz spectrum and returns:

- **Wood species** (classification head) with per-class probabilities
- **Density in kg/m³** (regression head)
- **Top attention components**: the PCA components the model weighted most, for interpretability

```
raw spectrum (512) ─► StandardScaler ─► PCA (80) ─► Spectral Attention ─► Shared MLP ─┬─► class head
                      └──────── preprocess.joblib ────────┘    └──────────── model.pt ───────────┴─► density head
```

> ⚠️ The bundled `artifacts/` come from **synthetic demo data** (`trained_on: synthetic-demo`).
> They exist only to exercise the API. Retrain on the real dataset (see below) before
> quoting any accuracy numbers from this service.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Visual demo page (synthetic samples) |
| GET | `/health` | Liveness check plus whether the model is loaded |
| GET | `/model/info` | Version, bands, PCA variance kept, test metrics, training source |
| POST | `/predict` | One spectrum `{"spectrum": [512 floats]}` |
| POST | `/predict/batch` | Up to 256 spectra `{"spectra": [[...], ...]}` |
| GET | `/monitoring/drift` | Input drift on the PCA features plus predicted-class distribution |
| GET | `/monitoring/latency` | p50 / p95 / max latency over the last 1000 predictions |

Live demo: https://sa-mtlnet-api.onrender.com (free tier, about a minute to wake)

Interactive docs: `http://127.0.0.1:8000/docs`

## Run locally

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements-dev.txt
python scripts/train_demo.py                         # creates artifacts/ (synthetic)
uvicorn app.main:app --reload
pytest -q
```

## Use the real dataset

Put the data in a CSV with 512 spectral columns plus `label` and `density`, then run:

```bash
python scripts/train_demo.py --data path/to/thz_wood.csv --version 1.0.0 --lam 1.0
```

If the original research code uses a different architecture, replace `SAMTLNet` in
`app/model.py`. Keep `forward(x) -> (logits, density_norm, attention_weights)` and export
with `save_artifacts()`.

## Docker

```bash
docker build -t sa-mtlnet-api .
docker run -p 8000:8000 sa-mtlnet-api
```

## Design decisions

- **Preprocessing ships with the model.** The scaler and PCA are saved as one sklearn pipeline and
  fitted on the training split only, so training and serving can't drift apart and no test data leaks in.
- **Input validation.** Wrong band count, NaN/Inf values or oversized batches return `422`
  before reaching the model.
- **Non-blocking inference.** Torch runs in a threadpool, so the async event loop stays responsive.
- **Drift monitoring.** A rolling window of the last 500 inputs is compared per PCA component
  against training statistics (z-score of the mean shift). This catches problems like sensor
  recalibration or a new species coming in.
- **Observability.** Every response carries an `X-Process-Time-ms` header, and p50/p95 latency
  is exposed.
- **Versioning.** Every response includes `model_version`, read from `metadata.json`.

## Next steps

Possible additions: ONNX export for faster CPU inference, Prometheus metrics, API-key auth,
and CI that runs `pytest` on every push.
