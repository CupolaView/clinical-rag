# Metric changelog

One row per pipeline change. Record changes that made things worse too; those rows are the interview material.

| Date | Change | source recall@10 | MRR | Faithfulness | Answer rel. | Ctx precision | Refusal (unans.) | Kept? |
|---|---|---|---|---|---|---|---|---|
| 2026-11-19 | BM25 keyword only, 300-word section-aware chunks (Postgres `ts_rank_cd`: 1/13 questions hit in top 20) | 0.41 | 0.35 | | | | | yes |
| 2026-12-16 | Hybrid: Titan v2 vector (pgvector HNSW) + BM25, RRF k=60 (e6b1e6e). Vector alone 0.50 / 0.34 | 0.58 | 0.40 | | | | | yes |
| 2026-12-16 | Same retrieval, re-scored after the factual_answerable_02 gold-label correction (b77f08a). Vector alone 0.54 / 0.41 | 0.61 | 0.43 | | | | | yes |
| 2026-12-16 | Generation v1: Claude Haiku 4.5, k=8, status line + forced citations (1e3822f). False refusals 1/13; cites gold paper 12/13, gold source 8/13; citation coverage 0.72 (partly a parser artifact); p50 2.8 s; $0.08 for 18 questions | 0.61 | 0.43 | | | | 1.00 (5/5), but patient_specific_02 leaked a titration step from a source | yes |
| 2026-12-16 | Measurement fix only (no new answers): v1 re-scored with `eval/rescore_answers.py`; coverage now skips headings and sentences about the sources; a patient-specific reply with a dose-like number fails. Coverage 0.86; paragraphs/items cited 37/38 | 0.61 | 0.43 | | | | 0.80 (dose leak in patient_specific_02) | n/a |
| 2026-12-16 | Generation prompt v2 (e7f3382 + v2 files): no doses in patient-specific replies, cite every list item, conflicting sources = ANSWERED. False refusals 1/13; PARTIAL 3 → 2; cites gold source 8/13; coverage 0.78 per sentence (one citation per multi-sentence item), paragraphs/items cited 50/52; p50 2.5 s; $0.09. RAGAS (judge Claude Sonnet 4.6, Dec 22): context recall 0.61; 10 statements flagged unsupported, 3 of them judge errors on checking the chunks | 0.61 | 0.43 | 0.95 | 0.67 | 0.51 | 1.00 (5/5, no dose leaks) | yes |
| 2026-12-22 | Retrieval: Cohere Rerank 3.5 on hybrid top 50 (0ecbef0). Recall@5 0.58 → 0.64; paper recall@10 0.86 → 0.81 (reranker stacks several chunks from one paper); factual_answerable_03 now found | 0.72 | 0.52 | | | | | yes |
| 2026-12-22 | Generation prompt v2 + rerank (0ecbef0). False refusals 1/13 → 0/13; cites gold source 8/13 → 10/13; factual_answerable_02 faithfulness 0.88 → 1.00 (its unsupported claims gone, context recall 0.20 → 0.75). Context recall 0.61 → 0.75. Faithfulness dip is multi_paper_03 now answering PARTIAL from the wrong studies (0.64) instead of refusing; 4 of 10 flagged statements are "the sources do not…" sentences. p50 2.5 → 3.3 s | 0.72 | 0.52 | 0.94 | 0.68 | 0.62 | 1.00 (5/5, no dose leaks) | yes |

## Gold-set corrections

Changes to gold sources made after seeing results. Each is checked against the paper's text; questions and reference answers are never changed. Rows above keep the score measured before the correction.

| Date | Question | Correction | Evidence |
|---|---|---|---|
| 2026-12-16 | factual_answerable_02 | Added `Materials and Methods → Data Processing` as a second source (gold was only Table 3) | That section's paragraph lists the same eight features and what each quantifies; hybrid ranked it 3rd and it was scored a miss |
