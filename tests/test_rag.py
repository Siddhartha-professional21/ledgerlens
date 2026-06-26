"""
Tests for the RAG Pipeline module.
Run with: pytest tests/test_rag.py -v
"""
from app.core.rag import build_rag_pipeline, query_rag


def test_pipeline_builds_successfully():
    index, chunks, model = build_rag_pipeline("data/sample_policy.pdf")
    assert index is not None
    assert len(chunks) > 0
    assert model is not None


def test_chunks_are_strings():
    _, chunks, _ = build_rag_pipeline("data/sample_policy.pdf")
    for chunk in chunks:
        assert isinstance(chunk, str)
        assert len(chunk) > 0


def test_query_returns_results():
    index, chunks, model = build_rag_pipeline("data/sample_policy.pdf")
    results = query_rag("authorization requirement", index, chunks, model)
    assert len(results) > 0


def test_query_result_structure():
    index, chunks, model = build_rag_pipeline("data/sample_policy.pdf")
    results = query_rag("vendor policy rules", index, chunks, model)
    for result in results:
        assert "rank"     in result
        assert "chunk"    in result
        assert "distance" in result


def test_top_k_controls_result_count():
    index, chunks, model = build_rag_pipeline("data/sample_policy.pdf")
    results = query_rag("spending limits", index, chunks, model, top_k=2)
    assert len(results) == 2


def test_authorization_query_finds_relevant_chunk():
    index, chunks, model = build_rag_pipeline("data/sample_policy.pdf")
    results = query_rag("transactions above 500 require authorization", index, chunks, model, top_k=1)
    # The top result should mention authorization or 500
    top_chunk = results[0]["chunk"].lower()
    assert "authoriz" in top_chunk or "500" in top_chunk