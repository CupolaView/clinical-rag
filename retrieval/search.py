"""Retrievers over the chunks table: vector, keyword, and the two fused with RRF.

    vector   cosine similarity between the question's Titan embedding and each chunk (HNSW in pgvector)
    lexical  BM25 over title + section + text (retrieval/bm25.py); chunk details read from Postgres
    hybrid   reciprocal rank fusion of the two lists: score = sum of 1 / (60 + rank)
    rerank   hybrid's top 50 reordered by Cohere Rerank 3.5 (retrieval/rerank.py)
    decomposed  one hybrid + rerank search per study a question names (retrieval/decompose.py)

Each returns a list of Hit, best first.

    python retrieval/search.py "Which features were used to detect pre-FOG gait from IMUs?"
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RRF_K = 60
_COLS = "chunk_id, pmcid, title, section, section_path, label, kind, text"


@dataclass
class Hit:
    chunk_id: str
    pmcid: str
    title: str
    section: str
    section_path: list[str]
    label: str
    kind: str
    text: str
    score: float
    retriever: str


def _hits(rows, retriever: str) -> list[Hit]:
    return [Hit(r[0], r[1], r[2], r[3], list(r[4]), r[5] or "", r[6], r[7], float(r[8]), retriever) for r in rows]


def vector_search(conn, query_vec, k: int = 20) -> list[Hit]:
    import numpy as np

    with conn.cursor() as cur:
        cur.execute(f"SET LOCAL hnsw.ef_search = {max(40, 2 * k)}")
        cur.execute(
            f"SELECT {_COLS}, 1 - (embedding <=> %s) AS score FROM chunks ORDER BY embedding <=> %s LIMIT %s",
            (np.asarray(query_vec, dtype=np.float32),) * 2 + (k,),
        )
        return _hits(cur.fetchall(), "vector")


def lexical_search(conn, query: str, k: int = 20, index=None) -> list[Hit]:
    from retrieval.bm25 import default_index

    ranked = (index or default_index()).search(query, k)
    if not ranked:
        return []
    with conn.cursor() as cur:
        cur.execute(f"SELECT {_COLS} FROM chunks WHERE chunk_id = ANY(%s)", ([cid for cid, _ in ranked],))
        rows = {r[0]: r for r in cur.fetchall()}
    missing = [cid for cid, _ in ranked if cid not in rows]
    if missing:
        raise RuntimeError(f"BM25 index and database disagree ({len(missing)} chunks not in Postgres, e.g. "
                           f"{missing[0]}); rebuild both with index/load.py --recreate")
    return _hits([(*rows[cid], score) for cid, score in ranked], "lexical")


def rrf(lists: list[list[Hit]], k: int = 20, rrf_k: int = RRF_K) -> list[Hit]:
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    for hits in lists:
        for rank, h in enumerate(hits, 1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            first.setdefault(h.chunk_id, h)
    ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))[:k]
    return [Hit(**{**first[c].__dict__, "score": scores[c], "retriever": "hybrid"}) for c in ranked]


def hybrid_search(conn, query: str, query_vec, k: int = 20, depth: int = 50, index=None) -> list[Hit]:
    return rrf([vector_search(conn, query_vec, depth), lexical_search(conn, query, depth, index)], k)


def reranked_search(conn, query: str, query_vec, k: int, reranker, candidates: int = 50, index=None) -> list[Hit]:
    """Hybrid search for `candidates` chunks, then keep the reranker's top k."""
    return reranker.rerank(query, hybrid_search(conn, query, query_vec, candidates, index=index), k)


def main() -> int:
    import psycopg
    from pgvector.psycopg import register_vector

    from index.config import bedrock_runtime, settings
    from index.embed import TitanEmbedder

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--retriever", choices=["vector", "lexical", "hybrid"], default="hybrid")
    args = p.parse_args()

    s = settings()
    with psycopg.connect(s.pg_conninfo) as conn:
        register_vector(conn)
        vec = None
        if args.retriever != "lexical":
            vec, _ = TitanEmbedder(bedrock_runtime(s), s.embed_model_id, s.embed_dims).embed(args.query)
        hits = (vector_search(conn, vec, args.k) if args.retriever == "vector"
                else lexical_search(conn, args.query, args.k) if args.retriever == "lexical"
                else hybrid_search(conn, args.query, vec, args.k))
    for i, h in enumerate(hits, 1):
        where = f"{h.section} ({h.label})" if h.label else h.section
        print(f"{i}. [{h.score:.3f}] {h.pmcid} | {where}\n   {h.title}\n   {h.text[:200]}…\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
