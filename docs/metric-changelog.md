# Metric changelog

One row per pipeline change. Record changes that made things worse too; those rows are the interview material.

| Date | Change | source recall@10 | MRR | Faithfulness | Answer rel. | Ctx precision | Refusal (unans.) | Kept? |
|---|---|---|---|---|---|---|---|---|
| 2026-11-19 | BM25 keyword only, 300-word section-aware chunks (Postgres `ts_rank_cd`: 1/13 questions hit in top 20) | 0.41 | 0.35 | | | | | yes |
