"""Reranker tests with a fake Bedrock client."""

import io
import json

import pytest

from retrieval.rerank import MAX_DOCS_PER_QUERY, CohereReranker, document_text
from retrieval.search import Hit


def hit(cid, text, label=""):
    return Hit(cid, cid.split(":")[0], f"Title {cid}", "Methods → Data Processing", ["Methods", "Data Processing"],
               label, "text", text, 0.01, "hybrid")


class FakeCohere:
    """Scores a document by how many of the query's words it contains."""

    def __init__(self, fail_first=0, code="ThrottlingException"):
        self.calls, self.fail_first, self.code = [], fail_first, code

    def invoke_model(self, modelId, body, contentType, accept):
        req = json.loads(body)
        self.calls.append((modelId, req))
        if self.fail_first:
            self.fail_first -= 1
            e = Exception("boom")
            e.response = {"Error": {"Code": self.code}}
            raise e
        words = set(req["query"].lower().split())
        scored = sorted(((i, sum(w in d.lower() for w in words) / 10) for i, d in enumerate(req["documents"])),
                        key=lambda x: -x[1])[:req["top_n"]]
        out = {"results": [{"index": i, "relevance_score": s} for i, s in scored]}
        return {"body": io.BytesIO(json.dumps(out).encode())}


HITS = [hit("PMC1:0001", "General background on gait."),
        hit("PMC2:0004", "Eight features were extracted from the IMU signals: turning degrees, symmetry...",
            label="Table 3"),
        hit("PMC3:0002", "IMU placement on the shank.")]


def test_request_body_matches_bedrock_contract():
    fake = FakeCohere()
    CohereReranker(fake, "cohere.rerank-v3-5:0").scores("q", ["a", "b"])
    model, req = fake.calls[0]
    assert model == "cohere.rerank-v3-5:0"
    assert req["api_version"] == 2 and req["documents"] == ["a", "b"] and req["top_n"] == 2
    assert req["max_tokens_per_doc"] == 1024


def test_document_text_carries_title_section_and_label():
    t = document_text(HITS[1])
    assert t.startswith("Title PMC2:0004\nSection: Methods → Data Processing (Table 3)\n\nEight features")


def test_rerank_reorders_and_keeps_top_k():
    out = CohereReranker(FakeCohere()).rerank("which features were extracted from imu signals", HITS, k=2)
    assert [h.chunk_id for h in out] == ["PMC2:0004", "PMC3:0002"]
    assert all(h.retriever == "rerank" for h in out) and out[0].score >= out[1].score
    assert out[0].label == "Table 3" and out[0].section_path == ["Methods", "Data Processing"]


def test_retries_transient_errors_but_not_bad_requests():
    r = CohereReranker(FakeCohere(fail_first=2))
    waits = []
    r.sleep = waits.append
    assert len(r.scores("q", ["a"])) == 1 and waits == [1, 2]
    bad = CohereReranker(FakeCohere(fail_first=1, code="ValidationException"))
    bad.sleep = lambda s: pytest.fail("must not retry a validation error")
    with pytest.raises(Exception, match="boom"):
        bad.scores("q", ["a"])


def test_limits():
    r = CohereReranker(FakeCohere())
    assert r.scores("q", []) == [] and r.rerank("q", [], 5) == []
    with pytest.raises(ValueError, match="one billed query"):
        r.scores("q", ["d"] * (MAX_DOCS_PER_QUERY + 1))


def test_reranked_search_takes_hybrid_candidates(monkeypatch):
    import retrieval.search as S

    seen = {}

    def fake_hybrid(conn, query, vec, k, depth=50, index=None):
        seen["k"] = k
        return HITS

    monkeypatch.setattr(S, "hybrid_search", fake_hybrid)
    out = S.reranked_search(None, "imu features extracted", [0.0], 1, CohereReranker(FakeCohere()), candidates=50)
    assert seen["k"] == 50 and [h.chunk_id for h in out] == ["PMC2:0004"]
