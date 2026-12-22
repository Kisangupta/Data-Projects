from app.rag import RAGEngine


def test_chunking_creates_overlapping_chunks():
    chunks = RAGEngine.split_text("word " * 500, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(chunks)
    assert chunks[0][-20:] in chunks[1]


def test_empty_text_returns_no_chunks():
    assert RAGEngine.split_text("   ") == []


def test_invalid_overlap_is_rejected():
    try:
        RAGEngine.split_text("some text", size=100, overlap=100)
    except ValueError:
        return
    raise AssertionError("Expected invalid chunk configuration to fail")
