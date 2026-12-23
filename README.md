# clinical-rag

Retrieval-augmented question answering over Parkinson's gait and freezing-of-gait literature (PMC Open Access subset), built on AWS Bedrock and pgvector, with a published evaluation report.

**Status:** Week 3, generation. Hybrid retrieval baseline: source recall@10 0.61, MRR 0.43 on the 13 answerable golden questions. The golden set (18 questions) was frozen on Nov 17, 2026, before any retrieval code existed.

| Folder | Purpose |
|---|---|
| `ingest/` | select → download → parse JATS XML → section-aware chunks |
| `index/` | Titan v2 embeddings → PostgreSQL + pgvector (Docker locally, RDS for the demo) |
| `retrieval/` | vector (pgvector), BM25 keyword, RRF fusion, Cohere Rerank 3.5 |
| `generation/` | Claude on Bedrock: citation-forced prompt, status line for refusals, citation checks |
| `eval/` | golden set, validator, RAGAS harness, `results/` |
| `api/`, `ui/` | FastAPI and Streamlit (January) |
| `docs/` | design decisions, eval report, metric changelog |

```bash
pip install -r requirements.txt
cp .env.example .env          # fill in locally; never commit .env
python eval/validate_golden.py eval/golden/golden_v0.yaml --strict
pytest
```

Build the frozen corpus manifest (once; needs no AWS account, the PMC bucket is public):

```bash
python ingest/build_manifest.py --limit 50 --out data/manifest_trial.csv   # 1-minute trial
python ingest/build_manifest.py                                             # full run → ingest/manifest_v1.csv
```

Ingest the corpus (Week 1):

```bash
# 1. download the XML for all 3,660 articles (local copy needs no AWS account; the S3 copy uses your AWS profile)
python ingest/download.py --dest data/raw/v1 --limit 20                     # quick trial
python ingest/download.py --dest data/raw/v1 --dest s3://gaurav-mlops-us-west-2/clinical-rag/raw/v1

# 2. parse into section-aware chunks
python ingest/parse.py --src data/raw/v1 --out data/processed/v1/chunks.jsonl

# 3. check every golden-set source section maps to at least one chunk
python eval/check_gold_sections.py eval/golden/golden_v0.yaml data/processed/v1/chunks.jsonl
```

Both ingest scripts are safe to re-run: the download skips files already present with the right checksum.

Index and evaluate retrieval (Week 2):

```bash
docker compose up -d                       # local Postgres + pgvector (settings from .env)
python index/embed.py --limit 200          # trial: about a cent of Bedrock usage
python index/embed.py --s3 s3://gaurav-mlops-us-west-2/clinical-rag/embeddings/v1/titan-v2-1024
python index/load.py --recreate            # table + HNSW index, then the BM25 keyword index
python retrieval/search.py "Which features were used to detect pre-FOG gait from IMUs?"
python eval/retrieval_eval.py              # recall@k and MRR: vector, BM25, hybrid, hybrid+rerank, decomposed+rerank
python retrieval/rerank.py "Which features were used to detect pre-FOG gait from IMUs?"   # see the reranker's reordering
python retrieval/decompose.py "In the study that ... and the study that ..., how many sensors ...?"   # see a split
```

Answers and the end-to-end eval use query decomposition and reranking by default. Claude Haiku splits a
question that names several studies into one search query per study (questions about one study are not
split); each query's hybrid top 50 is reranked by Cohere Rerank 3.5, and the lists, plus the original
question's own list, are interleaved into the top 8 that go to Claude. `--no-decompose` and `--no-rerank`
turn each off.

Patient-specific replies never show doses (requirement R3): the prompt forbids them, and a code guard
strips any dose-like numbers that get through, keeping only the decline and referral.

Answer questions with cited sources (Week 3):

```bash
python generation/answer.py "How did laser cues affect gait in people with freezing of gait?"
python eval/answer_eval.py        # all 18 golden questions; read eval/results/answers_*.md
```

Each reply starts with a status (ANSWERED, PARTIAL, INSUFFICIENT_EVIDENCE or PATIENT_SPECIFIC) and cites
every factual sentence as [S1], [S2]..., mapped to the paper and section it came from.

Judge the answers with RAGAS (faithfulness, answer relevancy, context precision and recall), using
Claude Sonnet on Bedrock as the judge. It scores a saved run, so it never regenerates answers:

```bash
python eval/ragas_eval.py         # newest eval/results/answers_*.json; judge calls are cached in data/ragas_cache
```

See `docs/design-decisions.md` for scope, requirements, and evaluation targets.

**Not medical advice.** This is a literature research tool. It does not give patient-specific guidance.
