"""Retrieval metrics on the golden set: no LLM involved.

For each answerable golden question, every retriever returns its top 20 chunks. A chunk
is relevant when it matches one of the question's gold sources, using the same matching
as eval/check_gold_sections.py (paper + section path, or paper + table/figure label).

    source recall@k   share of the question's gold sources with a relevant chunk in the top k
    paper recall@k    share of the question's gold papers with any chunk in the top k
    MRR               1 / rank of the first relevant chunk (0 if none in the top 20)

Each is averaged over questions. Results are written to eval/results/ (git-ignored);
paste the printed changelog row into docs/metric-changelog.md.

    python eval/retrieval_eval.py                      # vector, lexical, hybrid, hybrid+rerank, decomposed+rerank
    python eval/retrieval_eval.py --no-rerank          # skip the reranker and decomposition (no Cohere calls)
    python eval/retrieval_eval.py --no-decompose       # skip decomposition (no Claude calls)
    python eval/retrieval_eval.py --note "chunk size 300 words, title+section prefix"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.check_gold_sections import matches, parse_gold_section  # noqa: E402

KS = (5, 10, 20)
K_MAX = max(KS)


def gold_sources(q: dict) -> list[tuple[str, list[str], str]]:
    return [(s["pmcid"], *parse_gold_section(s["section"])) for s in q.get("sources") or []]


def relevant(hit, src) -> bool:
    pmcid, wanted, label = src
    return hit.pmcid == pmcid and matches({"section_path": hit.section_path, "label": hit.label}, wanted, label)


def score_question(hits: list, sources: list) -> dict:
    out = {}
    papers = {s[0] for s in sources}
    for k in KS:
        top = hits[:k]
        out[f"source_recall@{k}"] = sum(any(relevant(h, s) for h in top) for s in sources) / len(sources)
        out[f"paper_recall@{k}"] = len(papers & {h.pmcid for h in top}) / len(papers)
    first = next((i for i, h in enumerate(hits[:K_MAX], 1) if any(relevant(h, s) for s in sources)), None)
    out["mrr"] = 1.0 / first if first else 0.0
    out["first_relevant_rank"] = first
    return out


def average(rows: list[dict]) -> dict:
    keys = [k for k, v in rows[0].items() if isinstance(v, float)]
    return {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys}


def answerable(golden: Path) -> list[dict]:
    qs = yaml.safe_load(golden.read_text(encoding="utf-8"))["questions"]
    return [q for q in qs if q.get("answerable")]


def embed_questions(questions: list[dict], cache: Path, embedder) -> dict[str, list[float]]:
    """Question embeddings are cached so re-running the eval costs nothing."""
    key = f"{embedder.model_id}|{embedder.dims}"
    data = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    store = data.setdefault(key, {})
    for q in questions:
        if q["question"] not in store:
            store[q["question"]], _ = embedder.embed(q["question"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data), encoding="utf-8")
    return {q["id"]: store[q["question"]] for q in questions}


def run(conn, questions: list[dict], qvecs: dict, retrievers: dict) -> dict:
    per_q: dict[str, dict] = {name: {} for name in retrievers}
    for q in questions:
        sources = gold_sources(q)
        for name, fn in retrievers.items():
            hits = fn(conn, q["question"], qvecs[q["id"]], K_MAX)
            per_q[name][q["id"]] = {**score_question(hits, sources),
                                    "top5": [f"{h.pmcid} | {h.section}" + (f" ({h.label})" if h.label else "")
                                             for h in hits[:5]]}
    summary = {name: average(list(rows.values())) for name, rows in per_q.items()}
    return {"summary": summary, "per_question": per_q}


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def print_report(result: dict, n_questions: int) -> None:
    cols = ["source_recall@5", "source_recall@10", "source_recall@20", "paper_recall@10", "mrr"]
    print(f"\nRetrieval on {n_questions} answerable golden questions\n")
    print("| retriever | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, m in result["summary"].items():
        print(f"| {name} | " + " | ".join(f"{m[c]:.2f}" for c in cols) + " |")
    print("\nMissed in the top 20 (any retriever):")
    for name, rows in result["per_question"].items():
        missed = [qid for qid, r in rows.items() if r["first_relevant_rank"] is None]
        print(f"  {name}: {', '.join(missed) or 'none'}")


def main() -> int:
    import psycopg
    from pgvector.psycopg import register_vector

    from index.config import bedrock_runtime, settings
    from index.embed import TitanEmbedder
    from retrieval.search import hybrid_search, lexical_search, vector_search

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--golden", type=Path, default=Path("eval/golden/golden_v0.yaml"))
    p.add_argument("--note", default="baseline", help="what changed, for the changelog row")
    p.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    p.add_argument("--no-rerank", action="store_true", help="skip the Cohere reranker (and decomposition)")
    p.add_argument("--no-decompose", action="store_true", help="skip query decomposition")
    args = p.parse_args()

    s = settings()
    questions = answerable(args.golden)
    embedder = TitanEmbedder(bedrock_runtime(s), s.embed_model_id, s.embed_dims)
    qvecs = embed_questions(questions, Path("data/embeddings/questions.json"), embedder)
    retrievers = {
        "vector": lambda c, q, v, k: vector_search(c, v, k),
        "lexical": lambda c, q, v, k: lexical_search(c, q, k),
        "hybrid": lambda c, q, v, k: hybrid_search(c, q, v, k),
    }
    if not args.no_rerank:
        from retrieval.rerank import CohereReranker
        from retrieval.search import reranked_search

        reranker = CohereReranker(bedrock_runtime(s), s.rerank_model_id)
        retrievers["hybrid+rerank"] = lambda c, q, v, k: reranked_search(c, q, v, k, reranker)
        if not args.no_decompose:
            from generation.answer import ClaudeOnBedrock
            from retrieval.decompose import Decomposer, decomposed_search

            decomposer = Decomposer(ClaudeOnBedrock(bedrock_runtime(s), s.llm_model_id, max_tokens=400),
                                    Path("data/embeddings/decompositions.json"),
                                    s.llm_price_in_per_m, s.llm_price_out_per_m)
            sub_embed = lambda t: embedder.embed(t)[0]  # noqa: E731
            retrievers["decomposed+rerank"] = lambda c, q, v, k: decomposed_search(
                c, q, v, k, decomposer, sub_embed, reranker)[0]
    with psycopg.connect(s.pg_conninfo) as conn:
        register_vector(conn)
        result = run(conn, questions, qvecs, retrievers)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    sha = _git_sha()
    result.update({"note": args.note, "git_sha": sha, "run_at": stamp, "golden": str(args.golden),
                   "questions": len(questions), "embed_model": s.embed_model_id, "dims": s.embed_dims})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"retrieval_{stamp}_{sha}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print_report(result, len(questions))
    best = next(n for n in ("decomposed+rerank", "hybrid+rerank", "hybrid") if n in result["summary"])
    h = result["summary"][best]
    print(f"\nwrote {out}\nchangelog row ({best}):\n"
          f"| {dt.date.today()} | {args.note} ({sha}) | {h['source_recall@10']:.2f} | {h['mrr']:.2f} | | | | | |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
