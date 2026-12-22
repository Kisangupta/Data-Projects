from fastapi.testclient import TestClient

import app.main as main

client = TestClient(main.app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "InsureGuide" in response.text


def test_query_requires_index():
    original = main.engine
    try:
        class EmptyEngine:
            count = 0
        main.engine = EmptyEngine()
        response = client.post("/query", json={"question": "What is covered?"})
        assert response.status_code == 409
    finally:
        main.engine = original


def test_blank_question_is_rejected():
    response = client.post("/query", json={"question": "   "})
    assert response.status_code == 422
