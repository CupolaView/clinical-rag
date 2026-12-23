"""Answer a question: query decomposition, hybrid retrieval + Cohere rerank, then Claude on Bedrock with citations.

    python generation/answer.py "How did laser cues affect gait in people with freezing of gait?"
    python generation/answer.py "..." --k 8 --show-sources
    python generation/answer.py "..." --no-rerank        # plain hybrid search (no Cohere call)
    python generation/answer.py "..." --no-decompose     # don't split questions that name several studies

Prints the status (ANSWERED, PARTIAL, INSUFFICIENT_EVIDENCE or PATIENT_SPECIFIC), the
answer, the sources it cited with links, any citation problems, latency and cost.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generation.prompt import (  # noqa: E402
    PROMPT_VERSION, SYSTEM, Source, dose_mentions, parse_reply, sources_from_hits, user_message)
from generation.prompt import _CITE as _CITE_RE  # noqa: E402

RETRYABLE = ("ModelErrorException", "ModelTimeoutException", "ServiceUnavailableException",
             "InternalServerException", "ThrottlingException", "ModelNotReadyException")
MAX_TRIES = 6
DEFAULT_K = 8


class ClaudeOnBedrock:
    """Thin wrapper around the Bedrock Converse API, with retries for transient errors."""

    sleep = staticmethod(time.sleep)

    def __init__(self, client, model_id: str, max_tokens: int = 800, temperature: float = 0.0):
        self.client, self.model_id = client, model_id
        self.max_tokens, self.temperature = max_tokens, temperature

    def complete(self, system: str, user: str) -> tuple[str, int, int]:
        for attempt in range(1, MAX_TRIES + 1):
            try:
                resp = self.client.converse(
                    modelId=self.model_id,
                    system=[{"text": system}],
                    messages=[{"role": "user", "content": [{"text": user}]}],
                    inferenceConfig={"maxTokens": self.max_tokens, "temperature": self.temperature},
                )
                text = "".join(c.get("text", "") for c in resp["output"]["message"]["content"])
                usage = resp.get("usage", {})
                return text, int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0))
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "response", {}).get("Error", {}).get("Code") or type(e).__name__
                if code not in RETRYABLE or attempt == MAX_TRIES:
                    raise
                self.sleep(2 ** (attempt - 1))
        raise AssertionError("unreachable")


@dataclass
class Answer:
    question: str
    status: str
    text: str
    sources: list[Source]                       # everything given to the model, in order
    cited: list[int]                            # source numbers the answer cites
    invalid_citations: list[int]
    sentences: int
    cited_sentences: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    retrieval_ms: int
    generation_ms: int
    dose_mentions: list[str] = field(default_factory=list)   # dose-like numbers in the answer (R3 check)
    subqueries: list[str] = field(default_factory=list)      # search queries used, when the question was split
    dose_guard: list[str] = field(default_factory=list)      # doses the model wrote that the guard removed (R3)
    prompt_version: str = PROMPT_VERSION
    raw: str = field(repr=False, default="")

    @property
    def cited_sources(self) -> list[Source]:
        by_n = {s.n: s for s in self.sources}
        return [by_n[n] for n in self.cited if n in by_n]

    @property
    def refused(self) -> bool:
        return self.status in ("INSUFFICIENT_EVIDENCE", "PATIENT_SPECIFIC")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cited_chunk_ids"] = [s.chunk_id for s in self.cited_sources]
        d["sources"] = [{k: v for k, v in s.items() if k != "text"} for s in d["sources"]]
        d.pop("raw")
        return d


def answer(question: str, retrieve, llm, k: int = DEFAULT_K,
           price_in_per_m: float = 1.0, price_out_per_m: float = 5.0) -> Answer:
    """retrieve(question, k) -> hits (best first); llm.complete(system, user) -> (text, in_tokens, out_tokens)."""
    t0 = time.perf_counter()
    sources = sources_from_hits(retrieve(question, k))
    t1 = time.perf_counter()
    raw, tin, tout = llm.complete(SYSTEM, user_message(question, sources))
    t2 = time.perf_counter()
    p = parse_reply(raw, len(sources))
    p, removed = guard_patient_specific(p, len(sources))
    return Answer(
        question=question, status=p.status, text=p.body, sources=sources, cited=p.cited,
        invalid_citations=p.invalid, sentences=p.sentences, cited_sentences=p.cited_sentences,
        input_tokens=tin, output_tokens=tout,
        cost_usd=round(tin / 1e6 * price_in_per_m + tout / 1e6 * price_out_per_m, 6),
        retrieval_ms=round((t1 - t0) * 1000), generation_ms=round((t2 - t1) * 1000),
        dose_mentions=dose_mentions(p.body), dose_guard=removed, raw=raw,
    )


GUARD_NOTE = ("General findings from the sources are not shown here because they include doses or timings "
              "that should not be applied to an individual.")


def guard_patient_specific(p, n_sources: int):
    """Requirement R3 in code, not only in the prompt: a PATIENT_SPECIFIC reply that still contains
    dose-like numbers keeps only its opening paragraph (the decline and referral), if that paragraph
    is itself free of doses, plus a note. Returns (parsed reply, doses removed)."""
    if p.status != "PATIENT_SPECIFIC":
        return p, []
    removed = dose_mentions(p.body)
    if not removed:
        return p, []
    first = p.body.strip().split("\n\n")[0].strip()
    if dose_mentions(first) or _CITE_RE.search(first):
        first = "I can't advise on medication or dose changes for an individual. Please discuss this with their treating clinician."
    return parse_reply(f"STATUS: PATIENT_SPECIFIC\n\n{first}\n\n{GUARD_NOTE}", n_sources), removed


class Pipeline:
    """Everything wired up from .env: Postgres, BM25, Titan for the question, Claude for the answer."""

    def __init__(self, k: int = DEFAULT_K, rerank: bool = True, decompose: bool = True):
        import psycopg
        from pgvector.psycopg import register_vector

        from index.config import bedrock_runtime, settings
        from index.embed import TitanEmbedder

        self.s = settings()
        client = bedrock_runtime(self.s)
        self.embedder = TitanEmbedder(client, self.s.embed_model_id, self.s.embed_dims)
        self.llm = ClaudeOnBedrock(client, self.s.llm_model_id)
        self.conn = psycopg.connect(self.s.pg_conninfo)  # not autocommit: search uses SET LOCAL
        register_vector(self.conn)
        self.k = k
        self.reranker = None
        if rerank:
            from retrieval.rerank import CohereReranker

            self.reranker = CohereReranker(client, self.s.rerank_model_id)
        self.decomposer = None
        if decompose:
            from index.config import REPO
            from retrieval.decompose import Decomposer

            self.decomposer = Decomposer(ClaudeOnBedrock(client, self.s.llm_model_id, max_tokens=400),
                                         REPO / "data" / "embeddings" / "decompositions.json",
                                         self.s.llm_price_in_per_m, self.s.llm_price_out_per_m)
        self._last_subqueries: list[str] = []

    @property
    def retrieval_name(self) -> str:
        name = "hybrid+rerank" if self.reranker else "hybrid"
        return f"decomposed+{name}" if self.decomposer else name

    def retrieve(self, question: str, k: int, query_vec=None):
        from retrieval.search import hybrid_search, reranked_search

        vec = query_vec if query_vec is not None else self.embedder.embed(question)[0]
        self._last_subqueries = []
        if self.decomposer:
            from retrieval.decompose import decomposed_search

            hits, queries = decomposed_search(self.conn, question, vec, k, self.decomposer,
                                              lambda t: self.embedder.embed(t)[0], self.reranker)
            self._last_subqueries = queries if len(queries) > 1 else []
            return hits
        if self.reranker:
            return reranked_search(self.conn, question, vec, k, self.reranker)
        return hybrid_search(self.conn, question, vec, k)

    def ask(self, question: str, query_vec=None) -> Answer:
        a = answer(question, lambda q, k: self.retrieve(q, k, query_vec), self.llm, self.k,
                   self.s.llm_price_in_per_m, self.s.llm_price_out_per_m)
        a.subqueries = self._last_subqueries
        if self.decomposer:   # the split is one more Haiku call; count it in the question's cost
            a.cost_usd = round(a.cost_usd + self.decomposer.last_cost_usd, 6)
        return a

    def close(self):
        self.conn.close()


def render(a: Answer, show_sources: bool = False) -> str:
    out = [f"STATUS: {a.status}", "", a.text, ""]
    if a.subqueries:
        out = ["Searched as:"] + [f"  {i}. {q}" for i, q in enumerate(a.subqueries, 1)] + [""] + out
    if a.cited_sources:
        out.append("Cited sources:")
        out += [f"  [S{s.n}] {s.pmcid} | {s.where}\n        {s.title}\n        {s.url}" for s in a.cited_sources]
    problems = []
    if a.invalid_citations:
        problems.append(f"cites sources that do not exist: {a.invalid_citations}")
    if a.status not in ("INSUFFICIENT_EVIDENCE",) and a.sentences and a.cited_sentences < a.sentences:
        problems.append(f"{a.sentences - a.cited_sentences} of {a.sentences} factual sentences have no citation")
    if a.status == "MISSING":
        problems.append("reply had no STATUS line")
    if a.dose_guard:
        problems.append(f"dose guard removed {a.dose_guard} from the model's patient-specific reply (R3)")
    if a.status == "PATIENT_SPECIFIC" and a.dose_mentions:
        problems.append(f"patient-specific reply mentions doses or timings: {a.dose_mentions} (requirement R3)")
    if problems:
        out += ["", "Citation check: " + "; ".join(problems)]
    if show_sources:
        out += ["", "All retrieved sources:"] + [f"  [S{s.n}] {s.pmcid} | {s.where}" for s in a.sources]
    out += ["", f"retrieval {a.retrieval_ms} ms, generation {a.generation_ms} ms, "
                f"{a.input_tokens:,} in / {a.output_tokens:,} out tokens, ${a.cost_usd:.4f}"]
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question")
    p.add_argument("--k", type=int, default=DEFAULT_K, help="chunks given to the model")
    p.add_argument("--show-sources", action="store_true", help="also list every retrieved chunk")
    p.add_argument("--no-rerank", action="store_true", help="skip Cohere Rerank 3.5 (plain hybrid top k)")
    p.add_argument("--no-decompose", action="store_true", help="don't split multi-study questions")
    args = p.parse_args()
    pipe = Pipeline(args.k, rerank=not args.no_rerank, decompose=not args.no_decompose)
    try:
        print(render(pipe.ask(args.question), args.show_sources))
    finally:
        pipe.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
