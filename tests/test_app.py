import json
from pathlib import Path

import pytest

from app import app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def client():
    return app.test_client()


def load(name):
    return json.loads((EXAMPLES / f"{name}.json").read_text())


def test_real_fraud_is_caught(client):
    reply = client.post("/predict", json=load("fraud"))
    assert reply.status_code == 200
    assert reply.json["prediction"] == "Fraud"
    assert reply.json["score"] > 0.99


def test_normal_payment_passes(client):
    reply = client.post("/predict", json=load("normal"))
    assert reply.json["prediction"] == "Not Fraud"
    assert reply.json["score"] < 0.5


def test_new_merchant_still_gets_an_answer(client):
    reply = client.post("/predict", json=load("fraud") | {"merchant": "A shop it has never seen"})
    assert reply.status_code == 200


@pytest.mark.parametrize("change, message", [
    ({"category": "spaceships"}, "category"),
    ({"amt": "lots"}, "amt"),
    ({"trans_date_trans_time": "yesterday"}, "trans_date_trans_time"),
])
def test_bad_values_are_explained(client, change, message):
    reply = client.post("/predict", json=load("fraud") | change)
    assert reply.status_code == 400
    assert reply.json["error"].startswith(message)


def test_missing_field_is_named(client):
    payment = load("fraud")
    del payment["amt"]
    reply = client.post("/predict", json=payment)
    assert reply.status_code == 400
    assert "amt" in reply.json["error"]


@pytest.mark.parametrize("body", ["", "not json", "[]"])
def test_other_input_is_refused(client, body):
    assert client.post("/predict", data=body).status_code == 400


def test_home_page_loads(client):
    assert client.get("/").status_code == 200
