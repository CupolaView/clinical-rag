"""Query decomposition: one search query per study a question asks about.

A question like "In the study that did A, and the study that did B, how many sensors..."
asks about two different papers. One embedding of the whole question lands between them
and often finds neither. Here Claude Haiku first rewrites such a question into standalone
search queries, one per study or approach. Each query gets its own hybrid search and its
own rerank. Those lists, plus the original question's own list, are interleaved so every
study gets a share of the final top k without losing what the unsplit search found.

A question about one study (most of them) comes back unchanged as a single query, and then
retrieval is exactly hybrid + rerank.

Splits are cached in data/embeddings/decompositions.json, keyed by model, prompt version and
question, so the retrieval eval and the answer eval use the same split and re-runs are free.

    python retrieval/decompose.py "In the study that ... and the study that ..., how many sensors ...?"
"""

from __future__ import annotations

import json
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DECOMPOSE_VERSION = "d2"
MAX_QUERIES = 4

# d1 split questions by aspect ("how is X rated" + "what did earlier work propose"), which turned
# one-study questions into generic topic searches. d2 splits only by study, writes sentences, and
# the original question's own results are always merged in (see decomposed_search).
# The examples below are deliberately not golden-set questions.
SYSTEM = """You prepare search queries for a library of Parkinson's disease research papers.

Your only job is to decide whether a question refers to TWO OR MORE DIFFERENT STUDIES (or approaches that would be reported in different papers), and if so, to write one search query per study.

Split ONLY when the question clearly names several distinct studies or approaches, for example:
- "the study that did X, and the study that did Y"
- a numbered or listed set of approaches to compare: "(1) ..., (2) ..., (3) ..."

Do NOT split when the question is about one study or one topic, even if it asks several things about it, asks for a definition plus results, asks for background plus findings, or asks for arguments for and against. Asking many things about one study is still one study. When in doubt, do not split.

When you do split, each query must:
- be a natural sentence, not a keyword list;
- keep EVERY detail the question gives about that study (sensors, number of sensors, task, comparison, population, method) plus what is being asked about it;
- keep the condition terms (Parkinson's disease, Freezing of Gait);
- add nothing that is not in the question: no author names, years, results or guesses.

Examples

Question: In a study that used EEG to predict Freezing of Gait, which frequency bands were analysed, and why did the authors think those bands matter?
{"queries": ["In a study that used EEG to predict Freezing of Gait, which frequency bands were analysed, and why did the authors think those bands matter?"]}

Question: What are the advantages and disadvantages of treadmill training for gait in Parkinson's disease?
{"queries": ["What are the advantages and disadvantages of treadmill training for gait in Parkinson's disease?"]}

Question: In the trial that delivered vibrotactile cues through a wrist band, and the trial that used a smartphone metronome app, how long was each intervention and how was walking speed measured?
{"queries": ["In a trial that delivered vibrotactile cues through a wrist band to people with Parkinson's disease, how long was the intervention and how was walking speed measured?", "In a trial that used a smartphone metronome app for gait in Parkinson's disease, how long was the intervention and how was walking speed measured?"]}

Question: How do these approaches to detecting falls in Parkinson's disease compare in accuracy: (1) a single waist-worn accelerometer, (2) camera-based pose estimation at home?
{"queries": ["How accurate was fall detection in Parkinson's disease using a single waist-worn accelerometer?", "How accurate was fall detection in Parkinson's disease using camera-based pose estimation at home?"]}

At most 4 queries. Reply with JSON only, no other text: {"queries": ["...", "..."]}"""


def parse_queries(text: str, question: str) -> list[str]:
    """Pull the query list out of the model's reply; anything unusable falls back to the question."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        queries = json.loads(m.group(0))["queries"] if m else None
    except (ValueError, KeyError, TypeError):
        queries = None
    if not isinstance(queries, list):
        return [question]
    out, seen = [], set()
    for q in queries:
        if isinstance(q, str) and q.strip() and q.strip().lower() not in seen:
            seen.add(q.strip().lower())
            out.append(" ".join(q.split()))
    return out[:MAX_QUERIES] or [question]


class Decomposer:
    """llm.complete(system, user) -> (text, input_tokens, output_tokens), e.g. generation.answer.ClaudeOnBedrock."""

    def __init__(self, llm, cache_path: Path | None = None, price_in_per_m: float = 1.0,
                 price_out_per_m: float = 5.0):
        self.llm, self.cache_path = llm, cache_path
        self.price_in_per_m, self.price_out_per_m = price_in_per_m, price_out_per_m
        self._lock = threading.Lock()
        self._cache: dict = {}
        if cache_path and cache_path.exists():
            self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.last_cost_usd = 0.0          # cost of the most recent split (0 when it came from the cache)

    def _key(self, question: str) -> str:
        return f"{getattr(self.llm, 'model_id', 'llm')}|{DECOMPOSE_VERSION}|{' '.join(question.split())}"

    def split(self, question: str) -> list[str]:
        key = self._key(question)
        if key in self._cache:
            self.last_cost_usd = 0.0
            return list(self._cache[key])
        text, tin, tout = self.llm.complete(SYSTEM, f"Question:\n{question.strip()}")
        self.last_cost_usd = round(tin / 1e6 * self.price_in_per_m + tout / 1e6 * self.price_out_per_m, 6)
        queries = parse_queries(text, question)
        with self._lock:
            self._cache[key] = queries
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self._cache, indent=1), encoding="utf-8")
        return queries


def interleave(lists: list[list], k: int) -> list:
    """Round-robin over the per-query lists, skipping chunks already taken, until k are chosen."""
    out, seen = [], set()
    for rank in range(max((len(x) for x in lists), default=0)):
        for hits in lists:
            if rank < len(hits) and hits[rank].chunk_id not in seen:
                seen.add(hits[rank].chunk_id)
                out.append(hits[rank])
                if len(out) == k:
                    return out
    return out


def decomposed_search(conn, question: str, query_vec, k: int, decomposer, embed, reranker=None,
                      candidates: int = 50, index=None) -> tuple[list, list[str]]:
    """Returns (hits, sub-queries). embed(text) -> vector. With one sub-query this is plain (reranked) hybrid search.

    When the question is split, the original question's own list is merged in first, so a split
    can add chunks for each study but cannot push out the best chunks found without splitting.
    """
    from retrieval.search import Hit, hybrid_search, reranked_search

    queries = decomposer.split(question)
    if len(queries) == 1:
        if reranker:
            return reranked_search(conn, question, query_vec, k, reranker, candidates, index=index), queries
        return hybrid_search(conn, question, query_vec, k, index=index), queries
    def search(q, vec):
        if reranker:
            return reranked_search(conn, q, vec, k, reranker, candidates, index=index)
        return hybrid_search(conn, q, vec, k, index=index)

    per_query = [search(question, query_vec)]          # safety net: the unsplit result
    for q in queries:
        per_query.append(search(q, embed(q)))
    hits = interleave(per_query, k)
    return [Hit(**{**h.__dict__, "retriever": "decomposed"}) for h in hits], queries


def main() -> int:
    import argparse

    import psycopg
    from pgvector.psycopg import register_vector

    from generation.answer import ClaudeOnBedrock
    from index.config import REPO, bedrock_runtime, settings
    from index.embed import TitanEmbedder
    from retrieval.rerank import CohereReranker

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--k", type=int, default=8)
    args = p.parse_args()

    s = settings()
    client = bedrock_runtime(s)
    embedder = TitanEmbedder(client, s.embed_model_id, s.embed_dims)
    decomposer = Decomposer(ClaudeOnBedrock(client, s.llm_model_id, max_tokens=400),
                            REPO / "data" / "embeddings" / "decompositions.json",
                            s.llm_price_in_per_m, s.llm_price_out_per_m)
    with psycopg.connect(s.pg_conninfo) as conn:
        register_vector(conn)
        hits, queries = decomposed_search(conn, args.question, embedder.embed(args.question)[0], args.k,
                                          decomposer, lambda t: embedder.embed(t)[0],
                                          CohereReranker(client, s.rerank_model_id))
    print("Sub-queries:" if len(queries) > 1 else "Not split (one study or topic):")
    for i, q in enumerate(queries, 1):
        print(f"  {i}. {q}")
    print()
    for i, h in enumerate(hits, 1):
        where = f"{h.section} ({h.label})" if h.label else h.section
        print(f"{i}. [{h.score:.3f}] {h.pmcid} | {where}\n   {h.text[:180]}…\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
