# Credit card fraud detection

A small neural network that scores card payments for fraud, and the Flask API that serves it.

**[Try it in your browser](https://sh1vvy.com/#fraud)**. The demo runs this same trained network.

## Results

Measured once on a separate test set of 555,719 simulated payments ([notebook](Notebooks/TestDatasetEval.ipynb)):

| | |
|---|---|
| Fraud caught | 1,796 of 2,145 (84%) |
| Normal payments wrongly flagged | 16,032 of 553,574 (2.9%) |
| ROC-AUC at the 0.5 cut-off | 0.904 |

Fraud is so rare here that only about 1 flag in 10 is real. It would suit picking payments for a person to check, not blocking cards by itself.

One caveat: the test notebook fitted its text encoding and scaling again on the test data. The API uses the values from training, so its results on the same payments could be somewhat better or worse. That has not been measured yet.

## Run it

You need Python 3.10 or newer.

```bash
git clone --depth 1 https://github.com/sh1vvy/CreditCardFraudDetection.git
cd CreditCardFraudDetection
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 for a small test page, or call the API:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d @examples/fraud.json
```

```json
{"prediction": "Fraud", "score": 0.9998}
```

That example really was fraud. `examples/normal.json` is a payment that wasn't. A score above 0.5 counts as fraud. If a field is missing or can't be read, the API answers with status 400 and says which one.

To run the tests: `pip install pytest`, then `python -m pytest tests`.

## How it was trained

1. **Data:** 1.3 million simulated card payments, 0.58% of them fraud.
2. **Preparation:** text fields become numbers, then every field is scaled.
3. **Balance:** SMOTE adds made-up fraud examples to the training set, so the model can't do well by always answering "Not Fraud".
4. **Models:** logistic regression, a decision tree, a random forest, XGBoost and a neural network were compared. The saved model is the neural network: 15 inputs, layers of 64 and 32, and one output.

The training notebook is too big for GitHub to show, so [open it in nbviewer](https://nbviewer.org/github/sh1vvy/CreditCardFraudDetection/blob/master/Notebooks/CCFraudDecFinal.ipynb). The [earlier data exploration](https://nbviewer.org/github/sh1vvy/CreditCardFraudDetection/blob/master/Archive/CCFraudDetectionAnalysis.ipynb) is there too.

## What changed in December 2026

The first version of the API answered "Not Fraud" to almost everything. It sent the network raw numbers instead of scaled ones, and counted a payment as fraud only if the score was exactly 1. Its file paths also worked only on Windows.

All three are fixed. The API now runs the network in NumPy, so it no longer needs TensorFlow, and uses about 60 MB of memory. On 20,000 generated payments it gave the same answer as the original model on all but 2.

The scaler from training was never saved. Its values were recovered from the profile report of the same data, by [`scripts/export_model.py`](scripts/export_model.py).

## What's where

| | |
|---|---|
| `app.py`, `fraud_model.py` | The API and the model |
| `model/` | The network's weights and the values used to prepare inputs |
| `Notebooks/` | Training and evaluation |
| `Pickle_Files_for_Encoders_and_Model/` | The original training output |
| `Profile Reports/` | Data reports. Download them to open them |
| `Documentation and Extras/` | The 2024 project write-up |
| `Archive/` | Older versions, kept for reference |

## License

[MIT](LICENSE)
