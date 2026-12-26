"""The trained network and the preparation its inputs need, in plain NumPy."""
import json
from bisect import bisect_left
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent / "model"
THRESHOLD = 0.5

_prep = json.loads((MODEL / "preprocessing.json").read_text())
FEATURES = _prep["features"]
CLASSES = _prep["classes"]
_mean, _std = np.array(_prep["mean"]), np.array(_prep["std"])
with np.load(MODEL / "weights.npz") as _w:
    _layers = [(_w[f"w{i}"], _w[f"b{i}"]) for i in range(3)]


class BadTransaction(ValueError):
    """The transaction is missing a field, or one can't be used."""


def _date(value):
    seconds = datetime.fromisoformat(str(value)).replace(tzinfo=timezone.utc).timestamp()
    return float(np.interp(seconds, _prep["dates"]["seconds"], _prep["dates"]["position"]))


def _transaction_number(value):
    # These are random hex IDs, encoded in training by their sorted position.
    # The first 8 digits give that position to within about 0.1%.
    return int(str(value)[:8].ljust(8, "0"), 16) / 16**8 * _prep["trans_num_count"]


def _class(name, value):
    known, value = CLASSES[name], str(value)
    i = bisect_left(known, value)
    if i < len(known) and known[i] == value:
        return i
    if name in ("category", "gender"):
        raise ValueError(f"must be one of: {', '.join(known)}")
    # A new merchant, street or city goes where it would sort alphabetically.
    return min(i, len(known) - 1)


def encode(transaction):
    """Turn a transaction into the 15 numbers the network was trained on."""
    if not isinstance(transaction, dict):
        raise BadTransaction("Send one transaction as a JSON object.")
    missing = [f for f in FEATURES if f not in transaction]
    if missing:
        raise BadTransaction(f"Missing: {', '.join(missing)}")
    row = []
    for name in FEATURES:
        value = transaction[name]
        try:
            if name == "trans_date_trans_time":
                number = _date(value)
            elif name == "trans_num":
                number = _transaction_number(value)
            elif name in CLASSES:
                number = _class(name, value)
            else:
                number = float(value)
            if not np.isfinite(number):
                raise ValueError("must be a normal number")
        except (TypeError, ValueError) as error:
            raise BadTransaction(f"{name}: {error}") from error
        row.append(number)
    return np.array(row, dtype=float)


def network(rows):
    """Run scaled rows through the network: 15 inputs, 64, 32, then 1 score."""
    x = np.atleast_2d(rows)
    for weights, bias in _layers[:2]:
        x = np.maximum(x @ weights + bias, 0)
    weights, bias = _layers[2]
    return 1 / (1 + np.exp(-np.clip(x @ weights + bias, -500, 500)))[:, 0]


def score(transaction):
    """How sure the model is that a transaction is fraud, from 0 to 1."""
    return float(network((encode(transaction) - _mean) / _std)[0])
