"""BM25 keyword index over the chunks (bm25s, English stop words, Snowball stemming).

Postgres full-text ranking (ts_rank_cd) has no inverse document frequency, so in this
corpus words like "Parkinson" and "gait" (in nearly every chunk) count as much as the
rare terms that identify the right passage; on the golden set it found the right section
for 1 of 13 questions and took up to 30 s a query. BM25 found 9 of 13 in its top 20 in
about 2 ms, so keyword search lives here and Postgres holds the vectors.

The index is built from the same chunks.jsonl that index/load.py loads (it builds this
index too), and indexes the same text that is embedded: title + section + chunk text.

    python retrieval/bm25.py --build                    # rebuild on its own (about 15 s)
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

DEFAULT_DIR = Path("data/index/v1/bm25")


@lru_cache(maxsize=1)
def _stemmer():
    import Stemmer

    return Stemmer.Stemmer("english")


def tokenize(texts: list[str]) -> list[list[str]]:
    import bm25s

    return bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer(), return_ids=False, show_progress=False)


def build(chunks_path: Path, out_dir: Path = DEFAULT_DIR) -> dict:
    import bm25s

    ids, texts = [], []
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            ids.append(c["chunk_id"])
            texts.append(c["embed_text"])
    retriever = bm25s.BM25()  # k1 = 1.5, b = 0.75
    retriever.index(bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer(), show_progress=False),
                    show_progress=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(str(out_dir))
    (out_dir / "chunk_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    meta = {"chunks_file": str(chunks_path), "chunks": len(ids), "k1": 1.5, "b": 0.75,
            "tokenizer": "bm25s, English stop words, Snowball English stemmer", "indexed_field": "embed_text"}
    (out_dir / "bm25.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class BM25Index:
    def __init__(self, path: Path = DEFAULT_DIR):
        import bm25s

        if not (path / "chunk_ids.json").exists():
            raise FileNotFoundError(f"no BM25 index in {path}; run index/load.py or retrieval/bm25.py --build")
        self.retriever = bm25s.BM25.load(str(path))
        self.ids = json.loads((path / "chunk_ids.json").read_text(encoding="utf-8"))

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        tokens = tokenize([query])
        if not tokens[0]:
            return []
        docs, scores = self.retriever.retrieve(tokens, k=min(k, len(self.ids)), show_progress=False)
        # bm25s pads with score-0 rows when few chunks match; those are not matches
        return [(self.ids[int(d)], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]


@lru_cache(maxsize=4)
def default_index(path: str = str(DEFAULT_DIR)) -> BM25Index:
    return BM25Index(Path(path))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", action="store_true")
    p.add_argument("--chunks", type=Path, default=Path("data/processed/v1/chunks.jsonl"))
    p.add_argument("--out", type=Path, default=DEFAULT_DIR)
    args = p.parse_args()
    if not args.build:
        p.print_help()
        return 2
    print(json.dumps(build(args.chunks, args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
