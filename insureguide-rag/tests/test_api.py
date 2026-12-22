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
    assert "Review a life policy" in response.text
    assert 'id="file"' in response.text
    assert 'type="file"' in response.text
    assert 'accept="application/pdf,.pdf"' in response.text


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


def test_policy_review_rejects_non_pdf():
    response = client.post(
        "/review/life-policy",
        files={"file": ("policy.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400


def test_policy_review_rejects_invalid_pdf_header():
    response = client.post(
        "/review/life-policy",
        files={"file": ("policy.pdf", b"not really a pdf", "application/pdf")},
    )
    assert response.status_code == 422
