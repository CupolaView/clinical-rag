"""Second-stage reranking with Cohere Rerank 3.5 on Bedrock.

Hybrid search (fast, rough) returns about 50 candidate chunks; the reranker reads the
question together with each chunk (a cross-encoder) and reorders them by relevance. Only
the top few go to Claude. It can reorder what the first stage found, never add to it.

Bedrock bills reranking per query, where one query holds up to 100 chunks, so reranking
50 candidates is one billed query per question.

    python retrieval/rerank.py "Which features were used to detect pre-FOG gait from IMUs?"
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RETRYABLE = ("ModelErrorException", "ModelTimeoutException", "ServiceUnavailableException",
             "InternalServerException", "ThrottlingException", "ModelNotReadyException")
MAX_TRIES = 6
MAX_DOCS_PER_QUERY = 100      # Bedrock counts each 100 chunks as one billed query
MAX_TOKENS_PER_DOC = 1024     # longest chunks are ~1,000 words; the model truncates beyond this


def document_text(hit) -> str:
    """What the reranker reads: the same title + section context the chunk was embedded with."""
    where = f"{hit.section} ({hit.label})" if hit.label else hit.section
    return f"{hit.title}\nSection: {where}\n\n{hit.text}"


class CohereReranker:
    sleep = staticmethod(time.sleep)

    def __init__(self, client, model_id: str = "cohere.rerank-v3-5:0"):
        self.client, self.model_id = client, model_id

    def scores(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        """Return (index into documents, relevance score), best first."""
        if not documents:
            return []
        if len(documents) > MAX_DOCS_PER_QUERY:
            raise ValueError(f"{len(documents)} documents; keep it to {MAX_DOCS_PER_QUERY} (one billed query)")
        body = json.dumps({"api_version": 2, "query": query, "documents": documents,
                           "top_n": len(documents), "max_tokens_per_doc": MAX_TOKENS_PER_DOC})
        for attempt in range(1, MAX_TRIES + 1):
            try:
                resp = self.client.invoke_model(modelId=self.model_id, body=body,
                                                contentType="application/json", accept="application/json")
                out = json.loads(resp["body"].read())
                return [(int(r["index"]), float(r["relevance_score"])) for r in out["results"]]
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "response", {}).get("Error", {}).get("Code") or type(e).__name__
                if code not in RETRYABLE or attempt == MAX_TRIES:
                    raise
                self.sleep(2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def rerank(self, query: str, hits: list, k: int) -> list:
        """Reorder hits by reranker score and keep the top k. Each hit's score becomes the reranker's."""
        from retrieval.search import Hit

        ranked = self.scores(query, [document_text(h) for h in hits])
        return [Hit(**{**hits[i].__dict__, "score": s, "retriever": "rerank"}) for i, s in ranked[:k]]


def main() -> int:
    import argparse

    import psycopg
    from pgvector.psycopg import register_vector

    from index.config import bedrock_runtime, settings
    from index.embed import TitanEmbedder
    from retrieval.search import hybrid_search

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--depth", type=int, default=50, help="hybrid candidates passed to the reranker")
    args = p.parse_args()

    s = settings()
    client = bedrock_runtime(s)
    with psycopg.connect(s.pg_conninfo) as conn:
        register_vector(conn)
        vec, _ = TitanEmbedder(client, s.embed_model_id, s.embed_dims).embed(args.query)
        candidates = hybrid_search(conn, args.query, vec, args.depth)
    before = {h.chunk_id: i for i, h in enumerate(candidates, 1)}
    for i, h in enumerate(CohereReranker(client, s.rerank_model_id).rerank(args.query, candidates, args.k), 1):
        where = f"{h.section} ({h.label})" if h.label else h.section
        print(f"{i}. [{h.score:.3f}] (hybrid rank {before[h.chunk_id]}) {h.pmcid} | {where}\n   {h.text[:180]}…\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
