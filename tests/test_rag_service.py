"""Tests for the RAG answer step (no LLM or network calls)."""

import pytest
from langchain_core.messages import AIMessage


@pytest.mark.parametrize("effort, expected", [("medium", {"reasoning_effort": "medium"}), ("", {})])
def test_rules_answers_use_the_configured_reasoning_effort(monkeypatch, effort, expected):
    from backend.rag import rag_service

    calls = []

    class FakeLLM:
        def invoke(self, messages, fallback_messages, fallback_kwargs, **kwargs):
            calls.append(kwargs)
            return AIMessage(content="50% of the fare")

    passage = {
        "text": "50% of the fare",
        "metadata": {"source": "rules.pdf", "page": 1, "topic": "cancellation_refund"},
        "rerank_score": 1.0,
    }
    monkeypatch.setattr(rag_service, "rules_llm", FakeLLM())
    monkeypatch.setattr(rag_service, "rerank", lambda **kwargs: [passage])
    monkeypatch.setattr(rag_service.settings, "rag_reasoning_effort", effort)

    result = rag_service.answer_question("10 hours before departure?")

    assert calls == [expected]
    assert result["answer"] == "50% of the fare"


def test_fallback_gets_the_time_check_and_its_own_settings(monkeypatch):
    from backend.llm_service import FallbackLLM
    from backend.rag import rag_service

    seen = {}

    class Gemini:
        def invoke(self, messages, **kwargs):
            seen["gemini"] = (messages[-1][1], kwargs)
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    class Groq:
        def invoke(self, messages, **kwargs):
            seen["groq"] = (messages[-1][1], kwargs)
            return AIMessage(content="No refund")

    passage = {
        "text": "cancelled online up to four hours before the scheduled departure",
        "metadata": {"source": "rules.pdf", "page": 1, "topic": "cancellation_refund"},
        "rerank_score": 1.0,
    }
    monkeypatch.setattr(rag_service, "rules_llm", FallbackLLM(Gemini(), Groq()))
    monkeypatch.setattr(rag_service, "rerank", lambda **kwargs: [passage])

    result = rag_service.answer_question("Refund if I cancel 3 hours before departure?")

    assert result["answer"] == "No refund"
    assert "CALCULATED TIME CHECK" not in seen["gemini"][0]
    assert "3 hours is LESS than 4 hours" in seen["groq"][0]
    assert seen["groq"][1] == {"reasoning_effort": "none"}


@pytest.mark.parametrize(
    "question, hours",
    [
        ("Refund if I cancel 3 hours before departure?", 3),
        ("I cancel twenty four hours before the train leaves", 24),
        ("cancel 30 minutes before departure", 0.5),
        ("cancel 2 days before departure", 48),
        ("My train leaves in 5 hours. How much is deducted?", 5),
        # Not a single time before departure.
        ("The train is running more than three hours late", None),
        ("What if I cancel more than 48 hours before departure?", None),
        ("What is deducted between 48 and 12 hours before departure?", None),
        ("How much luggage can I carry in Sleeper class?", None),
    ],
)
def test_hours_before_departure(question, hours):
    from backend.rag.time_check import hours_before_departure

    assert hours_before_departure(question) == hours


def test_time_check_reads_limits_written_as_words():
    from backend.rag.time_check import time_check

    # Spacing as extracted from the IRCTC PDF.
    passages = ["between forty -eight hours (48) and up to twelve (12) hours", "up to four hours before"]

    text = time_check("cancel 10 hours before departure", passages)

    assert "10 hours is LESS than 48 hours" in text
    assert "10 hours is LESS than 12 hours" in text
    assert "10 hours is MORE than 4 hours" in text
    assert "from 48 hours up to 12 hours before departure does NOT apply" in text
    assert text.count("\n- ") == 4
    assert time_check("How much luggage is free?", passages) == ""


@pytest.mark.parametrize("hours, expected", [(47, (48, 12)), (13, (48, 12)), (10, (12, 4)), (5, (12, 4)), (3, None), (72, None)])
def test_time_check_picks_the_refund_range(hours, expected):
    from backend.rag.time_check import time_check

    passages = [
        "cancelled online between forty -eight hours (48) and up to twelve (12) hours before",
        "cancelled online within twelve (12) hours and up to four hours before",
    ]

    text = time_check(f"cancel {hours} hours before departure", passages)

    for start, end in [(48, 12), (12, 4)]:
        verdict = "APPLIES" if (start, end) == expected else "does NOT apply"
        assert f"from {start} hours up to {end} hours before departure {verdict}" in text
