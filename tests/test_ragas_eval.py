"""RAGAS harness tests with a fake judge: no AWS calls, but the real ragas 0.4.4 metric classes.

The fake judge fills whatever structured output each metric asks for. Statements containing
the word "invented" are judged unsupported, so the faithfulness detail can be checked.
"""

import asyncio
import os

import pytest

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
ragas = pytest.importorskip("ragas")

from eval.ragas_eval import build_samples, faithfulness_with_detail, score_all, strip_citations, summarise  # noqa: E402


def _fill(schema, defs, prompt, name=""):
    if "$ref" in schema:
        return _fill(defs[schema["$ref"].split("/")[-1]], defs, prompt, name)
    if "anyOf" in schema:
        return _fill(next(s for s in schema["anyOf"] if s.get("type") != "null"), defs, prompt, name)
    t = schema.get("type")
    if t == "object":
        return {k: _fill(v, defs, prompt, k) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        if name == "statements" and schema["items"].get("type") == "string":
            return ["Laser cues increased gait variability.", "An invented claim about dosing."]
        if name == "statements":  # NLI verdicts: echo both statements
            return [{"statement": s, "reason": "r", "verdict": 0 if "invented" in s else 1}
                    for s in ("Laser cues increased gait variability.", "An invented claim about dosing.")]
        return [_fill(schema["items"], defs, prompt, name)]
    if t == "integer":
        return 0 if name == "noncommittal" else 1
    if t == "number":
        return 1.0
    if t == "boolean":
        return True
    return "How did laser cues affect gait?" if name == "question" else "x"


def fake_judge():
    from ragas.llms.base import InstructorBaseRagasLLM

    class FakeJudge(InstructorBaseRagasLLM):
        def __init__(self):
            self.calls = 0

        def generate(self, prompt, response_model):
            self.calls += 1
            schema = response_model.model_json_schema()
            return response_model.model_validate(_fill(schema, schema.get("$defs", {}), prompt))

        async def agenerate(self, prompt, response_model):
            return self.generate(prompt, response_model)

    return FakeJudge()


class ConstEmbed:
    def embed(self, text):
        return [1.0, 0.0, 0.0], 1


SAMPLE = {"id": "q1", "status": "ANSWERED", "user_input": "How did laser cues affect gait?",
          "response": "Laser cues increased gait variability.", "reference": "They increased variability.",
          "retrieved_contexts": ["The laser device increased gait variability.", "Unrelated."]}


def test_strip_citations():
    assert strip_citations("Gait slowed [S1]. Variability rose [S2, S3]; cadence fell [S4; S5].") == \
        "Gait slowed. Variability rose; cadence fell."


def test_build_samples_uses_answerable_only_and_checks_chunks():
    data = {"rows": [{"id": "q1"}, {"id": "u1"}],
            "answers": [{"status": "ANSWERED", "text": "Variability rose [S1].", "sources": [{"chunk_id": "c1"}]},
                        {"status": "INSUFFICIENT_EVIDENCE", "text": "No.", "sources": [{"chunk_id": "c2"}]}]}
    golden = {"q1": {"question": " Q? ", "answerable": True, "reference_answer": "A\n b"},
              "u1": {"question": "U?", "answerable": False}}
    [s] = build_samples(data, golden, {"c1": "chunk one", "c2": "chunk two"})
    assert s == {"id": "q1", "status": "ANSWERED", "user_input": "Q?", "response": "Variability rose.",
                 "reference": "A b", "retrieved_contexts": ["chunk one"]}
    with pytest.raises(RuntimeError, match="not in Postgres"):
        build_samples(data, golden, {})


def test_faithfulness_detail_with_real_metric_class():
    from ragas.metrics.collections import Faithfulness

    out = asyncio.run(faithfulness_with_detail(Faithfulness(llm=fake_judge()), SAMPLE))
    assert out["value"] == 0.5 and out["statements"] == 2
    assert out["unsupported"][0]["statement"] == "An invented claim about dosing."


def test_all_four_metrics_run_and_summarise():
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness

    from eval.ragas_eval import make_embeddings

    judge = fake_judge()
    metrics = {"faithfulness": Faithfulness(llm=judge),
               "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=make_embeddings(ConstEmbed())),
               "context_precision": ContextPrecisionWithReference(llm=judge),
               "context_recall": ContextRecall(llm=judge)}
    refused = {**SAMPLE, "id": "q2", "status": "INSUFFICIENT_EVIDENCE"}
    res = asyncio.run(score_all([SAMPLE, refused], metrics, concurrency=2, log=lambda *_: None))
    assert set(res["q1"]) == {"status", "faithfulness", "answer_relevancy", "context_precision", "context_recall"}
    assert set(res["q2"]) == {"status", "context_precision", "context_recall"}  # refusals: retrieval metrics only
    assert all(isinstance(res["q1"][m]["value"], float) for m in metrics)
    s = summarise(res)
    assert s["faithfulness"]["mean"] == 0.5 and s["faithfulness"]["n"] == 1
    assert s["context_recall"]["n"] == 2 and s["unsupported_statements"] == 1


def test_one_failed_judgement_is_recorded_not_fatal():
    class Broken:
        async def ascore(self, **kw):
            raise TimeoutError("judge timed out")

    res = asyncio.run(score_all([SAMPLE], {"context_recall": Broken()}, log=lambda *_: None))
    assert res["q1"]["context_recall"]["value"] is None and "TimeoutError" in res["q1"]["context_recall"]["error"]
    assert summarise(res)["context_recall"]["errors"] == ["q1"]


def test_judge_sends_only_arguments_the_anthropic_sdk_accepts(monkeypatch):
    """The real Bedrock judge, without calling AWS: check what create() would receive."""
    import inspect

    from anthropic.resources.messages import AsyncMessages

    from eval.ragas_eval import make_judge

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    judge = make_judge("us.anthropic.claude-sonnet-4-6", "us-west-2", None, None)
    sent = judge._map_provider_params() if hasattr(judge, "_map_provider_params") else judge._map_anthropic_params()
    accepted = set(inspect.signature(AsyncMessages.create).parameters)
    assert set(sent) <= accepted, f"judge would send arguments the SDK rejects: {set(sent) - accepted}"
    assert sent.get("max_tokens") == 4096
