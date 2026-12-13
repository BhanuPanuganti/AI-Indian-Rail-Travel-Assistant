# RAG answer evaluation (LLM judge)

8 questions · judge: same Gemini model as the generator (scores are indicative).

| Metric | Value |
|---|---|
| Faithfulness | 0.875 |
| Answer relevance | 1.000 |
| Key-fact recall | 0.875 |
| Citation precision | 0.219 |
| Correct refusals (unanswerable) | nan |
| False refusals (answerable) | 0.000 |
| Answer latency p50 (s) | 4.336 |
| Answer latency p95 (s) | 6.493 |
| LLM calls (answer + judge) | 16 |
| Groq fallbacks | 0 |
| Errors | 0 |

## Answers to review (faithfulness < 0.8 or missing key facts)

- `cancel_11h` faithfulness 0.00, key facts 0/1
