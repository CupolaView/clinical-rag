"""Re-score a saved answers_*.json with the current parser and checks, without calling Bedrock.

Use it after changing how answers are measured (not how they are generated), so old and new
runs are compared with the same ruler.

    python eval/rescore_answers.py eval/results/answers_20261216-1412_1e3822f.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.answer_eval import score, summarise  # noqa: E402
from generation.answer import Answer  # noqa: E402
from generation.prompt import Source, dose_mentions, parse_reply  # noqa: E402


def load_answers(path: Path) -> tuple[dict, list[Answer]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    answers = []
    for d in data["answers"]:
        sources = [Source(text="", **{k: v for k, v in s.items() if k != "text"}) for s in d["sources"]]
        body = d["text"]
        p = parse_reply(f"STATUS: {d['status']}\n\n{body}" if d["status"] != "MISSING" else body, len(sources))
        answers.append(Answer(
            question=d["question"], status=d["status"], text=body, sources=sources, cited=p.cited,
            invalid_citations=p.invalid, sentences=p.sentences, cited_sentences=p.cited_sentences,
            input_tokens=d["input_tokens"], output_tokens=d["output_tokens"], cost_usd=d["cost_usd"],
            retrieval_ms=d["retrieval_ms"], generation_ms=d["generation_ms"], dose_mentions=dose_mentions(body),
            prompt_version=d.get("prompt_version", "v1")))
    return data, answers


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    golden = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("eval/golden/golden_v0.yaml")
    data, answers = load_answers(path)
    qs = {q["id"]: q for q in yaml.safe_load(golden.read_text(encoding="utf-8"))["questions"]}
    rows = [score(qs[r["id"]], a) for r, a in zip(data["rows"], answers)]
    print(json.dumps(summarise(rows), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
