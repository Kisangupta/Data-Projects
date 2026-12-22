import re

def _local_review(documents):
    """Deterministic evidence-only review; works without external API credentials."""
    terms = [
        ("Premium", ("premium", "instalment", "installment")),
        ("Sum assured", ("sum assured", "sum insured", "death benefit")),
        ("Policy term", ("policy term", "policy period", "term of the policy")),
        ("Premium payment term", ("premium payment term", "payment term")),
        ("Grace period", ("grace period",)),
        ("Free-look period", ("free look", "free-look")),
        ("Surrender", ("surrender", "paid-up")),
        ("Nominee", ("nominee", "beneficiary")),
        ("Maturity benefit", ("maturity benefit", "maturity value")),
        ("Exclusions", ("exclusion", "not covered", "shall not be payable")),
        ("Waiting period", ("waiting period",)),
        ("Claim conditions", ("claim", "intimation", "proof of death")),
    ]
    sentences = []
    for doc in documents:
        text = re.sub(r"\s+", " ", doc.get("text", "")).strip()
        for sentence in re.split(r"(?<=[.!?;])\s+", text):
            if len(sentence) > 35:
                sentences.append((sentence, doc.get("source", "Uploaded PDF"), doc.get("page")))
    all_text = " ".join(x[0] for x in sentences).lower()
    key_terms = []
    for label, variants in terms:
        if any(v in all_text for v in variants):
            match = next((x for x in sentences if any(v in x[0].lower() for v in variants)), None)
            if match:
                key_terms.append({"label": label, "value": match[0][:420],
                                  "source": f"{match[1]}, page {match[2] or 'N/A'}"})
    def findings(words):
        found = []
        for sentence, source, page in sentences:
            if any(w in sentence.lower() for w in words):
                found.append({"title": sentence[:110], "explanation": sentence[:420],
                              "source": f"{source}, page {page or 'N/A'}"})
            if len(found) >= 8:
                break
        return found
    benefits = findings(("benefit", "sum assured", "maturity", "death benefit", "bonus", "rider"))
    exclusions = findings(("exclusion", "excluded", "not covered", "shall not be payable", "suicide"))
    attention = []
    for sentence, source, page in sentences:
        low = sentence.lower()
        if any(w in low for w in ("grace period", "lapse", "surrender", "waiting period", "deduct", "charge", "exclusion", "free look")):
            attention.append({
                "title": sentence[:110], "severity": "Medium",
                "why_it_matters": sentence[:420],
                "what_to_check": "Confirm how this condition applies to your policy and ask the insurer about any deadlines, charges or exceptions.",
                "source": f"{source}, page {page or 'N/A'}"
            })
        if len(attention) >= 8:
            break
    first = " ".join(x[0] for x in sentences[:3])
    return {
        "document_summary": "Evidence-only first-pass review generated from the uploaded PDF. " + first[:650],
        "policy_type": "Life insurance wording (confirm with insurer)" if any(w in all_text for w in ("life assured", "sum assured", "death benefit", "nominee")) else "Not confirmed",
        "key_terms": key_terms,
        "benefits": benefits,
        "customer_attention": attention,
        "exclusions_and_limits": exclusions,
        "missing_or_unclear": [{"item": "Full policy context", "explanation": "This automated first pass only reports clauses found in extracted text. Check the complete policy schedule and wording for missing details."}],
        "questions_to_ask_insurer": [
            "What are the exact benefits and exclusions applicable to this policy?",
            "What happens if a premium is paid late or missed?",
            "What charges or deductions apply on surrender or discontinuance?",
            "Which documents and deadlines apply when making a claim?"
        ],
        "limitations": ["This is an extractive first-pass review, not a legal or insurance assessment.", "Scanned pages and text not extractable from the PDF are not analysed."],
        "review_notice": "Automated evidence-extraction demo only. Verify every term with the insurer and the complete policy wording.",
        "analysis_scope": "Evidence-only extraction; no external AI call or market benchmarking was used."
    }


def review_life_policy(documents, settings):
    """Generate a policy review. Local evidence extraction is the reliable demo fallback."""
    return _local_review(documents)
