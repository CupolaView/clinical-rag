# Metric changelog

One row per pipeline change. Record changes that made things worse too; those rows are the interview material.

| Date | Change | source recall@10 | MRR | Faithfulness | Answer rel. | Ctx precision | Refusal (unans.) | Kept? |
|---|---|---|---|---|---|---|---|---|
| 2026-11-19 | BM25 keyword only, 300-word section-aware chunks (Postgres `ts_rank_cd`: 1/13 questions hit in top 20) | 0.41 | 0.35 | | | | | yes |
| 2026-12-16 | Hybrid: Titan v2 vector (pgvector HNSW) + BM25, RRF k=60 (e6b1e6e). Vector alone 0.50 / 0.34 | 0.58 | 0.40 | | | | | yes |
| 2026-12-16 | Same retrieval, re-scored after the factual_answerable_02 gold-label correction (b77f08a). Vector alone 0.54 / 0.41 | 0.61 | 0.43 | | | | | yes |
| 2026-12-16 | Generation v1: Claude Haiku 4.5, k=8, status line + forced citations (1e3822f). False refusals 1/13; cites gold paper 12/13, gold source 8/13; citation coverage 0.72 (partly a parser artifact); p50 2.8 s; $0.08 for 18 questions | 0.61 | 0.43 | | | | 1.00 (5/5), but patient_specific_02 leaked a titration step from a source | yes |

## Gold-set corrections

Changes to gold sources made after seeing results. Each is checked against the paper's text; questions and reference answers are never changed. Rows above keep the score measured before the correction.

| Date | Question | Correction | Evidence |
|---|---|---|---|
| 2026-12-16 | factual_answerable_02 | Added `Materials and Methods → Data Processing` as a second source (gold was only Table 3) | That section's paragraph lists the same eight features and what each quantifies; hybrid ranked it 3rd and it was scored a miss |
