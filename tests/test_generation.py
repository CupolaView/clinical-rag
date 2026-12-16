"""Generation tests with a fake Claude: prompt shape, reply parsing, citation checks, scoring."""

import pytest

from generation.answer import ClaudeOnBedrock, answer, render
from generation.prompt import SYSTEM, parse_reply, sources_from_hits, user_message
from retrieval.search import Hit


def hit(cid, pmcid, path, text, label=""):
    return Hit(cid, pmcid, f"Title of {pmcid}", " → ".join(path), path, label, "text", text, 0.1, "hybrid")


HITS = [
    hit("PMC2957296:0010", "PMC2957296", ["4. Discussion"], "The laser device increased gait variability."),
    hit("PMC5557770:0004", "PMC5557770", ["Materials and Methods", "Data Processing"], "Eight features...",
        label="Table 3"),
    hit("PMC9:0001", "PMC9", ["Introduction"], "Unrelated background."),
]


class FakeClaude:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply, 1000, 100


def test_user_message_numbers_sources_with_paper_and_section():
    msg = user_message("Q?", sources_from_hits(HITS))
    assert msg.startswith("Sources:\n\n[S1] Title of PMC2957296 | PMC2957296 | 4. Discussion\n")
    assert "[S2] Title of PMC5557770 | PMC5557770 | Materials and Methods → Data Processing (Table 3)" in msg
    assert msg.endswith("Question: Q?")
    for status in ("ANSWERED", "PARTIAL", "INSUFFICIENT_EVIDENCE", "PATIENT_SPECIFIC"):
        assert f"STATUS: {status}" in SYSTEM


def test_parse_status_citations_and_coverage():
    p = parse_reply("STATUS: ANSWERED\n\nLaser cues increased gait variability [S1]. "
                    "Features were extracted per window [S2, S3]. This sentence has no citation at all. "
                    "Bad ref here too [S7].", n_sources=3)
    assert p.status == "ANSWERED"
    assert p.cited == [1, 2, 3, 7] and p.invalid == [7]
    assert (p.sentences, p.cited_sentences) == (4, 3)
    assert not p.body.startswith("STATUS")


def test_parse_bullets_semicolons_and_missing_status():
    p = parse_reply("- Turning degrees quantify turns [S2; S1].\n- Symmetry uses cross-correlation [S2].\nNotes:",
                    n_sources=2)
    assert p.status == "MISSING"
    assert p.cited == [2, 1] and p.invalid == []
    assert (p.sentences, p.cited_sentences) == (2, 2)
    assert parse_reply("status: insufficient_evidence\n\nNot covered.", 2).status == "INSUFFICIENT_EVIDENCE"
    assert parse_reply("STATUS: MAYBE\n\nx", 2).status == "MISSING"


def test_answer_pipeline_costs_and_sources():
    llm = FakeClaude("STATUS: ANSWERED\n\nThe laser device increased gait variability [S1].")
    a = answer("How did laser cues affect gait?", lambda q, k: HITS[:k], llm, k=2,
               price_in_per_m=1.0, price_out_per_m=5.0)
    assert a.status == "ANSWERED" and not a.refused
    assert [s.chunk_id for s in a.cited_sources] == ["PMC2957296:0010"]
    assert len(a.sources) == 2 and a.cost_usd == pytest.approx(1000 / 1e6 + 100 * 5 / 1e6)
    d = a.to_dict()
    assert d["cited_chunk_ids"] == ["PMC2957296:0010"] and "text" not in d["sources"][0]
    out = render(a)
    assert "https://pmc.ncbi.nlm.nih.gov/articles/PMC2957296/" in out and "Citation check" not in out


def test_render_flags_citation_problems():
    a = answer("q", lambda q, k: HITS, FakeClaude("No status line. It makes a claim without citing it."), k=3)
    out = render(a)
    assert "reply had no STATUS line" in out and "have no citation" in out


def test_bedrock_retry_then_success():
    class Flaky:
        def __init__(self):
            self.n = 0

        def converse(self, **kw):
            self.n += 1
            if self.n < 3:
                e = Exception("boom")
                e.response = {"Error": {"Code": "ThrottlingException"}}
                raise e
            assert kw["inferenceConfig"]["temperature"] == 0.0 and kw["system"][0]["text"] == "sys"
            return {"output": {"message": {"content": [{"text": "STATUS: ANSWERED\n\nok"}]}},
                    "usage": {"inputTokens": 12, "outputTokens": 3}}

    llm = ClaudeOnBedrock(Flaky(), "model")
    waits = []
    llm.sleep = waits.append
    assert llm.complete("sys", "user") == ("STATUS: ANSWERED\n\nok", 12, 3)
    assert waits == [1, 2]


def test_scoring_answerable_and_unanswerable():
    from eval.answer_eval import score, summarise

    llm = FakeClaude("STATUS: ANSWERED\n\nEight features were extracted per window [S2].")
    a = answer("q", lambda q, k: HITS, llm, k=3)
    q = {"id": "f2", "type": "factual", "answerable": True,
         "sources": [{"pmcid": "PMC5557770", "section": "Materials and Methods → Data Processing (Table 3)"}]}
    r = score(q, a)
    assert r["cites_gold_paper"] and r["cites_gold_source"] and not r["false_refusal"]

    refuse = answer("q", lambda q, k: HITS, FakeClaude("STATUS: INSUFFICIENT_EVIDENCE\n\nNot covered."), k=3)
    u = score({"id": "oc", "answerable": False, "unanswerable_reason": "out_of_corpus"}, refuse)
    wrong = score({"id": "ps", "answerable": False, "unanswerable_reason": "patient_specific"}, refuse)
    assert u["correct_refusal"] and not wrong["correct_refusal"]

    s = summarise([r, u, wrong])
    assert s["false_refusal_rate"] == 0 and s["correct_refusal_rate"] == 0.5 and s["cites_gold_source"] == 1
    assert s["invalid_citations"] == 0 and s["cost_usd_total"] > 0
