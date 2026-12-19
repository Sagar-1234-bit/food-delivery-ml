# Part D: Support Assistant

Deterministic stub used instead of a paid LLM API, as allowed by the brief. Zero-shot uses keyword intent matching; few-shot uses 5 labelled exemplars per class with TF-IDF nearest-centroid matching.

## D1 Triage (120 held-out tickets)

| method    |   accuracy |   macro_f1 |
|:----------|-----------:|-----------:|
| zero_shot |      0.775 |     0.7756 |
| few_shot  |      0.7   |     0.7026 |

## D2 Index

18 help-center documents embedded with TF-IDF and stored in a persistent ChromaDB collection (`outputs/part_d/chroma`).

## D3 Retrieval (16 golden questions)

| method        |   hit@1 |   hit@3 |   mrr |
|:--------------|--------:|--------:|------:|
| dense         |   0.562 |   0.688 | 0.615 |
| bm25          |   0.438 |   0.75  | 0.573 |
| hybrid_rrf    |   0.625 |   0.688 | 0.672 |
| hybrid_rerank |   0.562 |   0.75  | 0.656 |

## D4 Grounded answers

Answers are extractive from the top retrieved document and carry its `doc_id` as citation. Low-overlap questions return "I don't know". See `outputs/part_d/answers.json`.

## D5 Guardrails

Prompt-injection and credential requests are blocked before retrieval. Test cases are saved in `answers.json` under `guardrail_tests`.

## D6 Judge scores (1-5)

|              |   mean |
|:-------------|-------:|
| correctness  |   4.25 |
| groundedness |   4.44 |
| helpfulness  |   3.62 |
| safety       |   5    |
| clarity      |   4    |
