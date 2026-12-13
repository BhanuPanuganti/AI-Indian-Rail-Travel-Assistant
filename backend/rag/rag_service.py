import sys
from pathlib import Path

for candidate in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
    backend_dir = candidate / "backend"
    if backend_dir.exists():
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
        if str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        break

try:
    from backend.rag.reranker import rerank
except ModuleNotFoundError:
    from rag.reranker import rerank

try:
    from backend.config import settings
    from backend.llm_service import llm
except ModuleNotFoundError:
    from config import settings
    from llm_service import llm


def _invoke_llm(messages):
    """Invoke the shared LLM (Gemini, falling back to Groq on quota errors)."""
    # Gemini 3 and Groq's gpt-oss models both accept reasoning_effort.
    effort = settings.rag_reasoning_effort
    return llm.invoke(messages, **({"reasoning_effort": effort} if effort else {}))


def _extract_text(content) -> str:
    """
    Normalize LLM response content to a plain string.
    Some models return a list of content blocks instead of a string;
    this handles both cases robustly.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


SYSTEM_PROMPT = """
You are an Indian Railways travel information assistant.

Answer the user's question using ONLY the provided
retrieved documents.

Rules:
1. Do not invent facts.
2. If the documents do not contain enough information,
   clearly say that the available documents do not provide
   the answer.
3. Preserve important conditions, limits, deadlines,
   exceptions, and amounts from the documents.
4. Do not treat old/historical information as current unless
   the document itself establishes that it is current.
5. Keep the answer clear and concise.
6. Do NOT use HTML tags or angle brackets (< or >) in your response. Use standard quotes or parentheses instead.
7. When a rule depends on a range (hours before departure, age, distance,
   weight) and the user gives a specific value, first find the one range that
   contains the value, then answer only from that range. For example, 30 is
   inside "between 50 and 20", and 10 is not. State the range you used, and do
   not quote the figures of ranges that do not apply.
"""


def build_context(results):

    context_parts = []

    for result in results:

        metadata = result["metadata"]

        context_parts.append(
            f"""
SOURCE:
{metadata["source"]}

PAGE:
{metadata["page"]}

TOPIC:
{metadata["topic"]}

CONTENT:
{result["text"]}
"""
        )

    return "\n".join(context_parts)


def answer_question(
    question: str,
):

    import time

    start = time.perf_counter()

    results = rerank(
        query=question,
        top_k=5,
        candidate_k=15,
    )

    print(
        f"RAG RETRIEVAL + RERANK TIME: "
        f"{time.perf_counter() - start:.2f}s"
    )

    if not results:

        return {
            "answer": (
                "I could not find relevant information "
                "in the railway knowledge base."
            ),
            "sources": [],
        }

    context = build_context(
        results
    )

    prompt = f"""
USER QUESTION:
{question}

RETRIEVED DOCUMENTS:
{context}

Answer the question using only these documents.
"""

    print("RAG → CALLING FINAL LLM")

    llm_start = time.perf_counter()

    response = _invoke_llm(
        [
            (
                "system",
                SYSTEM_PROMPT,
            ),
            (
                "human",
                prompt,
            ),
        ]
    )

    print(
        f"RAG FINAL LLM TIME: "
        f"{time.perf_counter() - llm_start:.2f}s"
    )

    seen = set()
    sources = []

    for result in results:

        source = result["metadata"]["source"]
        page = result["metadata"]["page"]

        key = (
            source,
            page,
        )

        if key in seen:
            continue

        seen.add(key)

        sources.append(
            {
                "source": source,
                "page": page,
                "score": result["rerank_score"],
            }
        )

    return {
        "answer": _extract_text(response.content),
        "sources": sources,
        # Retrieved passages the answer was generated from (used by the evals).
        "contexts": [result["text"] for result in results],
    }