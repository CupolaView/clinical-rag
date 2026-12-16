"""Tests for embedding, loading and retrieval.

Embedding tests use a fake Bedrock client. The database tests need a PostgreSQL server
with pgvector and run only when CLINICAL_RAG_TEST_PG is set to a libpq connection string
for a user that may create databases, for example (with docker compose up running):

    $env:CLINICAL_RAG_TEST_PG = "host=localhost port=5432 user=rag password=<yours> dbname=clinical_rag"

Each run creates and drops its own throwaway database, so your loaded corpus is untouched.
"""

import io
import json
import math
import os
import uuid

import numpy as np
import pytest

from index.embed import MAX_CHARS, TitanEmbedder, embed_corpus

WORDS = ("gait", "sensor", "diet")


def fake_vec(text: str) -> list[float]:
    t = text.lower()
    v = [float(t.count(w)) for w in WORDS] + [0.1]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


class FakeBedrock:
    def __init__(self):
        self.calls = []

    def invoke_model(self, modelId, body, contentType, accept):
        req = json.loads(body)
        self.calls.append(req)
        out = {"embedding": fake_vec(req["inputText"]), "inputTextTokenCount": len(req["inputText"].split())}
        return {"body": io.BytesIO(json.dumps(out).encode())}


CHUNKS = [
    # chunk_id, pmcid, section_path, label, kind, text
    ("PMC1:0000", "PMC1", ["Methods", "Data acquisition"], "", "text", "Seven inertial sensor units recorded gait gait."),
    ("PMC1:0001", "PMC1", ["Results"], "Table 1", "table", "Table 1 Sensor sensitivity and specificity for freezing."),
    ("PMC2:0000", "PMC2", ["Discussion"], "", "text", "A ketogenic diet diet diet was feasible."),
    ("PMC2:0001", "PMC2", ["Introduction"], "", "text", "Diet and ketone bodies in the brain."),
    ("PMC3:0000", "PMC3", ["4. Discussion"], "", "text", "Laser cues worsened gait variability when freezing."),
]


def write_chunks(path):
    with path.open("w", encoding="utf-8") as f:
        for cid, pmcid, sp, label, kind, text in CHUNKS:
            sec = " → ".join(sp)
            f.write(json.dumps({"chunk_id": cid, "pmcid": pmcid, "title": f"Title {pmcid}", "license": "CC BY",
                                "section_path": sp, "section": sec, "label": label, "kind": kind, "text": text,
                                "embed_text": f"Title {pmcid}\nSection: {sec}\n\n{text}",
                                "n_words": len(text.split())}) + "\n")


# ------------------------------------------------------------------ embedding
def test_titan_request_body_and_truncation():
    fb = FakeBedrock()
    vec, tokens = TitanEmbedder(fb, "amazon.titan-embed-text-v2:0", 4).embed("x" * (MAX_CHARS + 500))
    assert fb.calls[0]["dimensions"] == 4 and fb.calls[0]["normalize"] is True
    assert len(fb.calls[0]["inputText"]) == MAX_CHARS
    assert len(vec) == 4 and tokens == 1


def test_embed_corpus_shards_and_resumes(tmp_path):
    chunks, out = tmp_path / "c.jsonl", tmp_path / "emb"
    write_chunks(chunks)
    fb = FakeBedrock()
    emb = TitanEmbedder(fb, "m", 4)
    s1 = embed_corpus(chunks, out, emb, shard_size=2, workers=2, log=lambda *_: None)
    assert (s1["shards"], s1["skipped"]) == (3, 0) and len(fb.calls) == 5
    ids = (out / "shard_00002.ids").read_text(encoding="utf-8").split("\n")[:-1]
    assert ids == ["PMC3:0000"]
    arr = np.load(out / "shard_00000.npy")
    assert arr.dtype == np.float32 and arr.shape == (2, 4)
    assert np.allclose(arr[0], fake_vec(json.loads(chunks.read_text().splitlines()[0])["embed_text"]))

    s2 = embed_corpus(chunks, out, emb, shard_size=2, workers=2, log=lambda *_: None)
    assert s2["skipped"] == 3 and len(fb.calls) == 5  # nothing re-embedded
    meta = json.loads((out / "embeddings.json").read_text())
    assert meta["chunks"] == 5 and meta["tokens_total"] > 0


class FlakyBedrock(FakeBedrock):
    """Fails the first `fails` calls with the given Bedrock error code."""

    def __init__(self, fails, code="ModelErrorException"):
        super().__init__()
        self.fails, self.code = fails, code

    def invoke_model(self, **kw):
        if self.fails > 0:
            self.fails -= 1
            err = Exception("boom")
            err.response = {"Error": {"Code": self.code}}
            raise err
        return super().invoke_model(**kw)


def test_transient_bedrock_errors_are_retried():
    emb = TitanEmbedder(FlakyBedrock(fails=3), "m", 4)
    waits = []
    emb.sleep = waits.append
    vec, _ = emb.embed("gait")
    assert len(vec) == 4 and waits == [1, 2, 4]


def test_persistent_or_non_retryable_errors_raise_with_chunk_id(tmp_path):
    from index import embed as E

    emb = TitanEmbedder(FlakyBedrock(fails=99), "m", 4)
    emb.sleep = lambda s: None
    with pytest.raises(RuntimeError, match="PMC9:0000 after"):
        emb.embed_many(["a", "b"], workers=1, ids=["PMC9:0000", "PMC9:0001"])
    bad = TitanEmbedder(FlakyBedrock(fails=1, code="ValidationException"), "m", 4)
    bad.sleep = lambda s: pytest.fail("must not retry a validation error")
    with pytest.raises(Exception, match="boom"):
        bad.embed("x")
    assert E.MAX_TRIES >= 5


# ------------------------------------------------------------------ metrics (no database)
def test_score_question():
    from eval.retrieval_eval import score_question
    from retrieval.search import Hit

    def hit(pmcid, path, label=""):
        return Hit("x", pmcid, "", " → ".join(path), path, label, "text", "", 0.0, "t")

    sources = [("PMC1", ["data acquisition"], ""), ("PMC1", [], "table 1"), ("PMC9", ["results"], "")]
    hits = [hit("PMC2", ["Results"]), hit("PMC1", ["Methods", "Data acquisition"]), hit("PMC1", ["Results"], "Table 1")]
    r = score_question(hits, sources)
    assert r["first_relevant_rank"] == 2 and r["mrr"] == 0.5
    assert r["source_recall@5"] == pytest.approx(2 / 3)
    assert r["paper_recall@5"] == pytest.approx(1 / 2)


def test_rrf_rewards_agreement():
    from retrieval.search import Hit, rrf

    def h(cid):
        return Hit(cid, "P", "", "", [], "", "text", "", 0.0, "x")

    fused = rrf([[h("a"), h("b"), h("c")], [h("c"), h("b"), h("d")]], k=4)
    assert [x.chunk_id for x in fused][:1] == ["b"] or [x.chunk_id for x in fused][:1] == ["c"]
    assert {x.chunk_id for x in fused} == {"a", "b", "c", "d"}
    assert all(x.retriever == "hybrid" for x in fused)


# ------------------------------------------------------------------ database
PG = os.environ.get("CLINICAL_RAG_TEST_PG")
needs_pg = pytest.mark.skipif(not PG, reason="set CLINICAL_RAG_TEST_PG to run database tests")


@pytest.fixture
def db(tmp_path):
    psycopg = pytest.importorskip("psycopg")
    name = f"clinical_rag_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(PG, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    conninfo = " ".join(p for p in PG.split() if not p.startswith("dbname=")) + f" dbname={name}"
    try:
        with psycopg.connect(conninfo) as conn:
            yield conn
    finally:
        with psycopg.connect(PG, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")


@pytest.fixture
def loaded(db, tmp_path):
    from index.load import load

    chunks, out = tmp_path / "c.jsonl", tmp_path / "emb"
    write_chunks(chunks)
    embed_corpus(chunks, out, TitanEmbedder(FakeBedrock(), "m", 4), shard_size=2, log=lambda *_: None)
    summary = load(db, chunks, out, recreate=True, log=lambda *_: None)
    assert summary["rows"] == 5 and summary["papers"] == 3 and summary["dimensions"] == 4
    from retrieval.bm25 import BM25Index, build

    build(chunks, tmp_path / "bm25")
    db.bm25 = BM25Index(tmp_path / "bm25")
    return db


@needs_pg
def test_load_builds_indexes_and_refuses_double_load(loaded, tmp_path):
    from index.load import load

    with loaded.cursor() as cur:
        cur.execute("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'")
        names = {r[0] for r in cur.fetchall()}
        cur.execute("SELECT section_path, label FROM chunks WHERE chunk_id = 'PMC1:0001'")
        assert cur.fetchone() == (["Results"], "Table 1")
    assert "chunks_embedding_hnsw" in names
    chunks, out = tmp_path / "c.jsonl", tmp_path / "emb"
    with pytest.raises(RuntimeError, match="not empty"):
        load(loaded, chunks, out, recreate=False, log=lambda *_: None)
    loaded.rollback()


@needs_pg
def test_retrievers(loaded):
    from pgvector.psycopg import register_vector

    from retrieval.search import hybrid_search, lexical_search, vector_search

    register_vector(loaded)
    v = vector_search(loaded, fake_vec("ketogenic diet"), k=2)
    assert {h.pmcid for h in v} == {"PMC2"} and v[0].score >= v[1].score

    lex = lexical_search(loaded, "Does freezing worsen?", k=5, index=loaded.bm25)  # stemming: worsened ~ worsen
    assert lex[0].chunk_id == "PMC3:0000"
    assert {h.chunk_id for h in lex} == {"PMC3:0000", "PMC1:0001"}
    assert lex[0].section_path == ["4. Discussion"] and lex[0].retriever == "lexical"
    assert lexical_search(loaded, "the and of", k=5, index=loaded.bm25) == []  # stop words only
    assert lexical_search(loaded, "zzqx", k=5, index=loaded.bm25) == []  # unknown word

    hyb = hybrid_search(loaded, "gait sensor freezing", fake_vec("gait sensor"), k=3, index=loaded.bm25)
    assert hyb[0].chunk_id == "PMC1:0001" or hyb[0].chunk_id == "PMC1:0000"
    assert all(h.retriever == "hybrid" for h in hyb)


@needs_pg
def test_retrieval_eval_end_to_end(loaded):
    from pgvector.psycopg import register_vector

    from eval.retrieval_eval import run
    from retrieval.search import lexical_search, vector_search

    register_vector(loaded)
    questions = [
        {"id": "q_diet", "question": "ketogenic diet", "answerable": True,
         "sources": [{"pmcid": "PMC2", "section": "Discussion"}]},
        {"id": "q_table", "question": "sensor sensitivity", "answerable": True,
         "sources": [{"pmcid": "PMC1", "section": "Results (Table 1)"}]},
    ]
    qvecs = {q["id"]: fake_vec(q["question"]) for q in questions}
    res = run(loaded, questions, qvecs, {
        "vector": lambda c, q, v, k: vector_search(c, v, k),
        "lexical": lambda c, q, v, k: lexical_search(c, q, k, index=loaded.bm25),
    })
    assert res["per_question"]["lexical"]["q_diet"]["first_relevant_rank"] == 1
    assert res["per_question"]["vector"]["q_table"]["source_recall@5"] == 1.0
    assert 0 < res["summary"]["vector"]["mrr"] <= 1
