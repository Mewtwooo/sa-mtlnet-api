"""Write the synthetic spectra used by the demo page (seed differs from training)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_demo import synthetic_dataset  # noqa: E402

X, y, d, classes = synthetic_dataset(n_per_class=5, seed=2026)
samples = [{"wood_class": classes[c], "density": round(float(dens), 1),
            "spectrum": [round(float(v), 4) for v in row]} for row, c, dens in zip(X, y, d)]
out = ROOT / "app" / "static" / "samples.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"classes": classes, "samples": samples}, separators=(",", ":")))
print(out, out.stat().st_size, "bytes")
