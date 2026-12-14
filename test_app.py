from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_home():
    assert client.get("/").status_code == 200

def test_predict_spam():
    r = client.post("/predict", json={"message": "You won FREE prize call now"})
    assert r.status_code == 200
    assert r.json()["prediction"] in ["spam", "ham"]

def test_predict_ham():
    r = client.post("/predict", json={"message": "Are we meeting for lunch tomorrow?"})
    assert r.status_code == 200
