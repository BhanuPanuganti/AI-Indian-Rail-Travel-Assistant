# RAG answer evaluation (LLM judge)

45 questions · judge: same Gemini model as the generator (scores are indicative).

| Metric | Value |
|---|---|
| Faithfulness | 1.000 |
| Answer relevance | 1.000 |
| Key-fact recall | 0.908 |
| Citation precision | 0.325 |
| Correct refusals (unanswerable) | 1.000 |
| False refusals (answerable) | 0.024 |
| Answer latency p50 (s) | 3.471 |
| Answer latency p95 (s) | 8.601 |
| LLM calls (answer + judge) | 90 |
| Groq fallbacks | 0 |
| Errors | 0 |

## Answers to review (faithfulness < 0.8 or missing key facts)

- `booking_hours` faithfulness 1.00, key facts 0/2
- `tatkal_sleeper_max` faithfulness 1.00, key facts 1/2
- `tatkal_refund` faithfulness 1.00, key facts 1/2
- `pet_dog_classes` faithfulness 1.00, key facts 1/3
- `concession_students_hometown` faithfulness 1.00, key facts 1/2
- `duplicate_ticket_after_chart` faithfulness 1.00, key facts 1/2
