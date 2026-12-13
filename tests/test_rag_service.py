"""Tests for the RAG answer step (no LLM or network calls)."""

import pytest
from langchain_core.messages import AIMessage


@pytest.mark.parametrize("effort, expected", [("medium", {"reasoning_effort": "medium"}), ("", {})])
def test_rules_answers_use_the_configured_reasoning_effort(monkeypatch, effort, expected):
    from backend.rag import rag_service

    calls = []

    class FakeLLM:
        def invoke(self, messages, **kwargs):
            calls.append(kwargs)
            return AIMessage(content="50% of the fare")

    passage = {
        "text": "50% of the fare",
        "metadata": {"source": "rules.pdf", "page": 1, "topic": "cancellation_refund"},
        "rerank_score": 1.0,
    }
    monkeypatch.setattr(rag_service, "llm", FakeLLM())
    monkeypatch.setattr(rag_service, "rerank", lambda **kwargs: [passage])
    monkeypatch.setattr(rag_service.settings, "rag_reasoning_effort", effort)

    result = rag_service.answer_question("10 hours before departure?")

    assert calls == [expected]
    assert result["answer"] == "50% of the fare"
