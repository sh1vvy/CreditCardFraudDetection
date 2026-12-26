"""Build the small files in model/ from the original training output.

Only needed if the model changes. Run from the repo root, with h5py, joblib and
scikit-learn installed:

    python scripts/export_model.py

The StandardScaler used in training was never saved. Its means and standard
deviations are read back from the profile report of the same training data.
"""
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import h5py
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "Pickle_Files_for_Encoders_and_Model"
REPORT = ROOT / "Profile Reports" / "profiling_final2.html"
OUT = ROOT / "model"

FEATURES = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt",
    "gender", "street", "city", "zip", "lat", "long", "trans_num",
    "unix_time", "merch_lat", "merch_long",
]
NUMBER = r"(-?[\d.]+)(?: × 10\|(-?\d+))?"


def read_scaler():
    page = REPORT.read_text(encoding="utf8", errors="ignore")
    page = re.sub(r"<(script|style|svg).*?</\1>", "", page, flags=re.S)
    page = html.unescape(re.sub(r"<[^>]+>", "\n", page))
    text = re.sub(r"\s*\n\s*", "|", page)

    def number(label, section):
        m = re.search(label + r"\|" + NUMBER, section)
        return float(m[1]) * 10 ** int(m[2] or 0)

    mean, std = [], []
    at = text.index("|trans_date_trans_time|Real")
    for name in FEATURES:
        m = re.search(r"\|" + name + r"\|(Real number|Categorical|Boolean)", text[at:])
        at += m.start()
        if m[1] == "Real number":
            end = text.find("Monotonicity", at)
            section = text[at:end if end > 0 else at + 3000]
            mean.append(number(r"\|Mean", section))
            std.append(number("Standard deviation", section))
        else:  # gender is 0 or 1, so its share of 1s gives both values
            counts = dict(re.findall(r"\|([01])\|(\d+)\|", text[at:at + 1500]))
            share = int(counts["1"]) / (int(counts["0"]) + int(counts["1"]))
            mean.append(share)
            std.append((share * (1 - share)) ** 0.5)
        at += 10
    return mean, std


def classes(name):
    return joblib.load(SOURCE / f"{name}_encoder.pkl").classes_


def main():
    OUT.mkdir(exist_ok=True)
    layers = {}
    with h5py.File(SOURCE / "deep_learning_model.h5") as f:
        for i, name in enumerate(("dense", "dense_1", "dense_2")):
            group = f[f"model_weights/{name}/sequential/{name}"]
            layers[f"w{i}"], layers[f"b{i}"] = group["kernel"][:], group["bias"][:]
    np.savez(OUT / "weights.npz", **layers)

    mean, std = read_scaler()
    times = classes("trans_date_trans_time")
    # Dates were encoded as their position in the sorted list of 1.27 million
    # training dates. One in every 1,000 is enough to find that position again.
    kept = sorted({*range(0, len(times), 1000), len(times) - 1})
    seconds = [
        int(datetime.fromisoformat(times[i]).replace(tzinfo=timezone.utc).timestamp())
        for i in kept
    ]
    data = {
        "features": FEATURES,
        "mean": mean,
        "std": std,
        "classes": {n: list(classes(n)) for n in ("merchant", "category", "gender", "street", "city")},
        "dates": {"seconds": seconds, "position": kept},
        "trans_num_count": len(classes("trans_num")),
    }
    (OUT / "preprocessing.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    main()
