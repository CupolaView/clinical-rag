"""RAGAS scores for a saved answer run, judged by a stronger Claude model on Bedrock.

Reads an answers_*.json written by eval/answer_eval.py (no new answers are generated),
reloads each answer's retrieved chunks from Postgres, and scores the answerable questions:

    faithfulness        share of the answer's statements that the retrieved chunks support
                        (unsupported statements are listed, so you can see what was made up)
    answer_relevancy    how directly the answer addresses the question (judge writes questions
                        the answer would fit; cosine similarity to the real one, Titan embeddings)
    context_precision   are the chunks that help answer the question ranked near the top?
                        (judged against your reference answer)
    context_recall      share of the reference answer's claims found in the retrieved chunks

Unanswerable questions are left out: their correctness is the refusal check in answer_eval.
Faithfulness and answer relevancy are scored only for replies that answered (ANSWERED or PARTIAL).

The judge defaults to Claude Sonnet 4.6, a larger model than the Haiku that wrote the answers,
so the system is not grading itself with the same model. It is still the same model family:
treat the scores as a consistent yardstick between runs, and read the unsupported statements.

Judge calls are cached in data/ragas_cache, so re-running on the same answers costs nothing.

    python eval/ragas_eval.py                                   # newest answers_*.json
    python eval/ragas_eval.py eval/results/answers_20261216-1426_e7f3382.json
    python eval/ragas_eval.py --only factual_answerable_01 --metrics faithfulness
"""

from __future__ import annotations

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # RAGAS otherwise sends usage analytics to its makers

import argparse  # noqa: E402
import asyncio  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_JUDGE = "us.anthropic.claude-sonnet-4-6"
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
ANSWERED = ("ANSWERED", "PARTIAL")
_CITATION = re.compile(r"\s*\[S\d+(?:\s*[,;]\s*S?\d+)*\]")


def strip_citations(text: str) -> str:
    """The judge should weigh the claims, not the [S1] markers."""
    return _CITATION.sub("", text).strip()


# ------------------------------------------------------------------ samples
def build_samples(answers_json: dict, golden: dict, chunk_texts: dict[str, str]) -> list[dict]:
    """One sample per answerable question, with what each metric needs."""
    samples = []
    for row, ans in zip(answers_json["rows"], answers_json["answers"]):
        q = golden.get(row["id"])
        if not q or not q.get("answerable"):
            continue
        ids = [s["chunk_id"] for s in ans["sources"]]
        missing = [c for c in ids if c not in chunk_texts]
        if missing:
            raise RuntimeError(f"{row['id']}: {len(missing)} retrieved chunks are not in Postgres "
                               f"(e.g. {missing[0]}); was the index rebuilt since this run?")
        samples.append({
            "id": row["id"],
            "status": ans["status"],
            "user_input": q["question"].strip(),
            "response": strip_citations(ans["text"]),
            "reference": " ".join(str(q.get("reference_answer", "")).split()),
            "retrieved_contexts": [chunk_texts[c] for c in ids],
        })
    return samples


def fetch_chunk_texts(conninfo: str, chunk_ids: list[str]) -> dict[str, str]:
    import psycopg

    with psycopg.connect(conninfo) as conn, conn.cursor() as cur:
        cur.execute("SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(%s)", (chunk_ids,))
        return dict(cur.fetchall())


# ------------------------------------------------------------------ judge and embeddings
def make_judge(model: str, region: str, profile: str | None, cache_dir: Path | None):
    from anthropic import AsyncAnthropicBedrock
    from ragas.llms import llm_factory

    cache = None
    if cache_dir is not None:
        from ragas.cache import DiskCacheBackend

        cache = DiskCacheBackend(cache_dir=str(cache_dir))
    client = AsyncAnthropicBedrock(aws_region=region, aws_profile=profile, max_retries=8)
    # No temperature/top_p: the current Anthropic SDK (2.x) rejects them, and ragas leaves them out for Claude
    # unless they are set explicitly. Judge outputs are cached, so re-runs on the same answers are identical.
    return llm_factory(model, provider="anthropic", client=client, cache=cache, max_tokens=4096)


def make_embeddings(embedder):
    """Wrap our Titan embedder in the interface RAGAS's answer relevancy expects."""
    from ragas.embeddings.base import BaseRagasEmbedding

    class TitanRagasEmbedding(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs) -> list[float]:
            return embedder.embed(text)[0]

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

    return TitanRagasEmbedding()


# ------------------------------------------------------------------ scoring
async def faithfulness_with_detail(metric, s: dict) -> dict:
    """Same computation as Faithfulness.ascore (ragas 0.4.4), keeping the per-statement verdicts."""
    statements = await metric._create_statements(s["user_input"], s["response"])
    if not statements:
        return {"value": float("nan"), "statements": 0, "unsupported": []}
    verdicts = await metric._create_verdicts(statements, "\n".join(s["retrieved_contexts"]))
    items = list(verdicts.statements)
    if not items:
        return {"value": float("nan"), "statements": 0, "unsupported": []}
    unsupported = [{"statement": v.statement, "judge_reason": getattr(v, "reason", "")} for v in items if not v.verdict]
    return {"value": (len(items) - len(unsupported)) / len(items), "statements": len(items),
            "unsupported": unsupported}


async def score_all(samples: list[dict], metrics: dict, concurrency: int = 4, log=print) -> dict:
    sem = asyncio.Semaphore(concurrency)
    results: dict[str, dict] = {s["id"]: {"status": s["status"]} for s in samples}

    async def run(sid: str, name: str, coro):
        async with sem:
            try:
                out = await coro
                results[sid][name] = out if isinstance(out, dict) else {"value": float(out.value)}
            except Exception as e:  # noqa: BLE001 - one failed judgement must not lose the rest
                results[sid][name] = {"value": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            log(f"  {sid:26s} {name:18s} {_fmt(results[sid][name].get('value'))}")

    jobs = []
    for s in samples:
        answered = s["status"] in ANSWERED
        if "faithfulness" in metrics and answered:
            jobs.append(run(s["id"], "faithfulness", faithfulness_with_detail(metrics["faithfulness"], s)))
        if "answer_relevancy" in metrics and answered:
            jobs.append(run(s["id"], "answer_relevancy",
                            metrics["answer_relevancy"].ascore(user_input=s["user_input"], response=s["response"])))
        if "context_precision" in metrics:
            jobs.append(run(s["id"], "context_precision", metrics["context_precision"].ascore(
                user_input=s["user_input"], reference=s["reference"], retrieved_contexts=s["retrieved_contexts"])))
        if "context_recall" in metrics:
            jobs.append(run(s["id"], "context_recall", metrics["context_recall"].ascore(
                user_input=s["user_input"], retrieved_contexts=s["retrieved_contexts"], reference=s["reference"])))
    await asyncio.gather(*jobs)
    return results


def _fmt(v) -> str:
    return "error" if v is None else ("n/a" if isinstance(v, float) and math.isnan(v) else f"{v:.2f}")


def summarise(results: dict) -> dict:
    out = {}
    for m in METRICS:
        vals = [r[m]["value"] for r in results.values() if m in r and isinstance(r[m].get("value"), (int, float))
                and not math.isnan(r[m]["value"])]
        errors = [sid for sid, r in results.items() if m in r and r[m].get("value") is None]
        if vals or errors:
            out[m] = {"mean": round(sum(vals) / len(vals), 3) if vals else None, "n": len(vals), "errors": errors}
    out["unsupported_statements"] = sum(len(r.get("faithfulness", {}).get("unsupported", [])) for r in results.values())
    return out


def newest_answers(results_dir: Path) -> Path:
    runs = sorted(results_dir.glob("answers_*.json"))
    if not runs:
        raise SystemExit(f"no answers_*.json in {results_dir}; run eval/answer_eval.py first")
    return runs[-1]


def main() -> int:
    from index.config import bedrock_runtime, settings
    from index.embed import TitanEmbedder

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("answers", nargs="?", type=Path, help="answers_*.json (default: the newest)")
    p.add_argument("--golden", type=Path, default=Path("eval/golden/golden_v0.yaml"))
    p.add_argument("--judge", default=os.environ.get("JUDGE_MODEL_ID") or DEFAULT_JUDGE)
    p.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    p.add_argument("--only", nargs="+", metavar="ID")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    s = settings()
    path = args.answers or newest_answers(Path("eval/results"))
    data = json.loads(path.read_text(encoding="utf-8"))
    golden = {q["id"]: q for q in yaml.safe_load(args.golden.read_text(encoding="utf-8"))["questions"]}
    if args.only:
        keep = set(args.only)
        data["rows"], data["answers"] = map(list, zip(*[(r, a) for r, a in zip(data["rows"], data["answers"])
                                                        if r["id"] in keep])) if keep else ([], [])
    ids = sorted({src["chunk_id"] for a in data["answers"] for src in a["sources"]})
    samples = build_samples(data, golden, fetch_chunk_texts(s.pg_conninfo, ids))

    from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness

    judge = make_judge(args.judge, s.aws_region, s.aws_profile, None if args.no_cache else Path("data/ragas_cache"))
    builders = {
        "faithfulness": lambda: Faithfulness(llm=judge),
        "answer_relevancy": lambda: AnswerRelevancy(
            llm=judge, embeddings=make_embeddings(TitanEmbedder(bedrock_runtime(s), s.embed_model_id, s.embed_dims))),
        "context_precision": lambda: ContextPrecisionWithReference(llm=judge),
        "context_recall": lambda: ContextRecall(llm=judge),
    }
    metrics = {m: builders[m]() for m in args.metrics}
    print(f"scoring {len(samples)} answerable questions from {path.name} with judge {args.judge}")
    results = asyncio.run(score_all(samples, metrics, args.concurrency))

    summary = summarise(results)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M")
    out = path.with_name(f"ragas_{stamp}_from_{path.stem}.json")
    out.write_text(json.dumps({"answers_file": str(path), "judge": args.judge, "run_at": stamp,
                               "summary": summary, "per_question": results}, indent=2, default=str) + "\n",
                   encoding="utf-8")

    print("\n" + json.dumps(summary, indent=2))
    for sid, r in results.items():
        for u in r.get("faithfulness", {}).get("unsupported", []):
            print(f"  UNSUPPORTED  {sid}: {u['statement'][:160]}")
    print(f"\nwrote {out}")
    fa, ar, cp = (summary.get(m, {}).get("mean") for m in ("faithfulness", "answer_relevancy", "context_precision"))
    print(f"changelog (Faithfulness | Answer rel. | Ctx precision): {fa} | {ar} | {cp}"
          f"   context recall: {summary.get('context_recall', {}).get('mean')}")
    return 0 if not any(v.get("errors") for k, v in summary.items() if isinstance(v, dict)) else 1


if __name__ == "__main__":
    sys.exit(main())
