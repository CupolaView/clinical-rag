"""Query decomposition: parsing the split, caching it, interleaving, and the search wiring (no AWS, no DB)."""

import json

from retrieval.decompose import Decomposer, decomposed_search, interleave, parse_queries
from retrieval.search import Hit

Q = "In the study that did A, and the study that did B, how many sensors were used?"


def hit(cid, pmcid="PMC1"):
    return Hit(cid, pmcid, "t", "s", ["s"], "", "text", "x", 0.0, "rerank")


class FakeLLM:
    model_id = "fake-haiku"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, user):
        self.calls += 1
        assert "Question:" in user
        return self.reply, 100, 20


def test_parse_queries_reads_json_even_with_surrounding_text():
    assert parse_queries('Sure:\n{"queries": ["a  b", "c"]}\n', Q) == ["a b", "c"]


def test_parse_queries_falls_back_to_question():
    for bad in ["no json here", '{"queries": "a"}', '{"q": ["a"]}', '{"queries": []}', '{"queries": [1, ""]}']:
        assert parse_queries(bad, Q) == [Q]


def test_parse_queries_dedupes_and_caps():
    reply = json.dumps({"queries": ["a", "A", "b", "c", "d", "e"]})
    assert parse_queries(reply, Q) == ["a", "b", "c", "d"]


def test_split_is_cached_on_disk_and_costed(tmp_path):
    cache = tmp_path / "decompositions.json"
    llm = FakeLLM('{"queries": ["study A sensors", "study B sensors"]}')
    d = Decomposer(llm, cache)
    assert d.split(Q) == ["study A sensors", "study B sensors"]
    assert d.last_cost_usd == round(100 / 1e6 * 1.0 + 20 / 1e6 * 5.0, 6)
    assert d.split(Q) == ["study A sensors", "study B sensors"] and llm.calls == 1 and d.last_cost_usd == 0.0
    d2 = Decomposer(FakeLLM("unused"), cache)           # a new process reads the same split
    assert d2.split(Q) == ["study A sensors", "study B sensors"] and d2.llm.calls == 0


def test_interleave_round_robins_and_skips_duplicates():
    a = [hit("a1"), hit("shared"), hit("a3")]
    b = [hit("shared"), hit("b2"), hit("b3")]
    assert [h.chunk_id for h in interleave([a, b], 5)] == ["a1", "shared", "b2", "a3", "b3"]
    assert [h.chunk_id for h in interleave([a, []], 2)] == ["a1", "shared"]


def test_single_query_is_plain_reranked_search(monkeypatch):
    import retrieval.search as search

    calls = []
    monkeypatch.setattr(search, "reranked_search",
                        lambda conn, q, vec, k, rr, cand=50, index=None: calls.append(q) or [hit("x")])
    d = Decomposer(FakeLLM(json.dumps({"queries": [Q]})))
    hits, queries = decomposed_search(None, Q, [0.0], 8, d, embed=lambda t: 1 / 0, reranker=object())
    assert queries == [Q] and calls == [Q] and hits[0].retriever == "rerank"   # no extra embedding


def test_split_question_searches_each_query_and_interleaves(monkeypatch):
    import retrieval.search as search

    def fake(conn, q, vec, k, rr, cand=50, index=None):
        assert vec == f"vec:{q}"
        return [hit(f"{q}-{i}", pmcid=q) for i in range(k)]

    monkeypatch.setattr(search, "reranked_search", fake)
    d = Decomposer(FakeLLM('{"queries": ["A", "B"]}'))
    hits, queries = decomposed_search(None, Q, "vec:" + Q, 6, d, embed=lambda t: f"vec:{t}", reranker=object())
    assert queries == ["A", "B"]
    # the original question's own list comes first (safety net), then one list per study
    assert [h.chunk_id for h in hits] == [f"{Q}-0", "A-0", "B-0", f"{Q}-1", "A-1", "B-1"]
    assert {h.retriever for h in hits} == {"decomposed"}


def test_without_reranker_uses_hybrid_per_query(monkeypatch):
    import retrieval.search as search

    monkeypatch.setattr(search, "hybrid_search",
                        lambda conn, q, vec, k, depth=50, index=None: [hit(f"{q}-{i}") for i in range(k)])
    d = Decomposer(FakeLLM('{"queries": ["A", "B"]}'))
    hits, _ = decomposed_search(None, Q, [0.0], 4, d, embed=lambda t: [0.0], reranker=None)
    assert [h.chunk_id for h in hits] == [f"{Q}-0", "A-0", "B-0", f"{Q}-1"]


def test_pipeline_defaults_rerank_on_and_decompose_off():
    import inspect

    from generation.answer import Pipeline

    params = inspect.signature(Pipeline.__init__).parameters
    assert params["rerank"].default is True and params["decompose"].default is False


def test_d2_prompt_is_versioned_and_uses_no_golden_questions():
    from pathlib import Path

    import yaml

    from retrieval import decompose

    assert decompose.DECOMPOSE_VERSION == "d2"          # new cache key, so d1 splits are not reused
    golden = yaml.safe_load(Path("eval/golden/golden_v0.yaml").read_text(encoding="utf-8"))["questions"]
    for q in golden:
        assert " ".join(q["question"].split())[:60] not in " ".join(decompose.SYSTEM.split())
