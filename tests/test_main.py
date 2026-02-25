from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)

def test_read_main():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}

def test_prediction_spam():
    payload = {"content": "WINNER! You have won a 1000 dollar prize. Click here now!"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "spam"

def test_prediction_ham():
    payload = {"content": "Hey, are we still meeting for coffee at 5?"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == "ham"