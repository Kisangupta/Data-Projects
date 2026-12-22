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



def test_local_policy_review_returns_structured_sections_without_api_key():
    from app.life_review import review_life_policy

    docs = [{
        "text": "The policyholder shall pay a premium every year. The sum assured is payable as a death benefit. The policy has a grace period of 30 days. Exclusions apply during the waiting period.",
        "source": "sample-policy.pdf",
        "page": 2,
    }]
    class Settings:
        groq_api_key = ""

    result = review_life_policy(docs, Settings())
    assert result["key_terms"]
    assert result["benefits"]
    assert result["customer_attention"]
    assert result["review_notice"]


def test_rag_returns_evidence_without_api_key():
    from app.rag import RAGEngine

    engine = RAGEngine()
    engine.cfg.groq_api_key = ""
    docs = [{"text": "The policy provides a death benefit to the nominee.", "source": "sample.md", "page": 1}]
    engine.add_documents(docs)
    passages = engine.retrieve("death benefit nominee", 1)
    answer, abstained = engine.generate("death benefit nominee", passages)
    assert "sample.md" in answer
    assert not abstained


def test_policy_review_rejects_resume_text(monkeypatch):
    resume_text = (
        "Professional Summary. Data Scientist with work experience in insurance claims. "
        "Education and technical skills include Python and machine learning. "
        "Built analytics for insurance policies and claim risk across customer portfolios."
    )
    monkeypatch.setattr(
        main.engine,
        "parse_file",
        lambda filename, raw: [{"text": resume_text, "source": filename, "page": 1}],
    )
    response = client.post(
        "/review/life-policy",
        files={"file": ("Resume_Krishna.pdf", b"%PDF-fake-content", "application/pdf")},
    )
    assert response.status_code == 422
    assert "does not appear to contain life insurance policy wording" in response.json()["detail"]


def test_policy_review_accepts_distinctive_policy_wording(monkeypatch):
    policy_text = (
        "Policy Number 12345. The life assured is covered under this policy schedule. "
        "The sum assured is payable as a death benefit. The nominee will receive the maturity benefit. "
        "The policyholder must pay premiums according to the premium payment term stated in the schedule. "
        "A grace period applies when a premium is not paid by its due date. The policy wording also explains "
        "the conditions for surrender value, exclusions, and the process for submitting a claim."
    )
    monkeypatch.setattr(
        main.engine,
        "parse_file",
        lambda filename, raw: [{"text": policy_text, "source": filename, "page": 1}],
    )
    monkeypatch.setattr(
        main,
        "review_life_policy",
        lambda docs, cfg: {"policy_type": "Life insurance wording"},
    )
    response = client.post(
        "/review/life-policy",
        files={"file": ("sample-policy.pdf", b"%PDF-fake-content", "application/pdf")},
    )
    assert response.status_code == 200
    assert response.json()["policy_type"] == "Life insurance wording"
