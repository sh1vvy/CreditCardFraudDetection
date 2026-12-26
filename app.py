import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from fraud_model import THRESHOLD, BadTransaction, score

app = Flask(__name__)
EXAMPLE = json.loads((Path(__file__).resolve().parent / "examples" / "fraud.json").read_text())


@app.get("/")
def home():
    return render_template("index.html", example=json.dumps(EXAMPLE, indent=2))


@app.post("/predict")
def predict():
    try:
        value = score(request.get_json(force=True, silent=True))
    except BadTransaction as error:
        return jsonify(error=str(error)), 400
    return jsonify(prediction="Fraud" if value > THRESHOLD else "Not Fraud", score=round(value, 4))


if __name__ == "__main__":
    app.run(port=5000)
