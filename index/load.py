"""Load chunks and their embeddings into PostgreSQL + pgvector, then build the indexes.

Creates (or, with --recreate, rebuilds) one table:

    chunks(chunk_id, pmcid, title, license, section, section_path, label, kind, text,
           n_words, embedding vector(D))

with an HNSW index on the embeddings (cosine) for vector search. It then builds the BM25
keyword index (retrieval/bm25.py) from the same chunks file, so the two always match.

    python index/load.py --recreate
    python index/load.py --recreate --limit 2000      # matches a trial embed run

Postgres comes from docker-compose.yml locally (see README); the same script works
against RDS by changing the PG* settings in .env.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index.config import settings  # noqa: E402

COLUMNS = ["chunk_id", "pmcid", "title", "license", "section", "section_path", "label", "kind", "text", "n_words",
           "embedding"]


def schema_sql(dims: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     text PRIMARY KEY,
    pmcid        text NOT NULL,
    title        text NOT NULL,
    license      text,
    section      text NOT NULL,
    section_path text[] NOT NULL,
    label        text,
    kind         text NOT NULL,
    text         text NOT NULL,
    n_words      integer NOT NULL,
    embedding    vector({dims}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_pmcid ON chunks (pmcid);
"""


INDEX_SQL = [
    "SET maintenance_work_mem = '1GB'",
    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops) "
    "WITH (m = 16, ef_construction = 64)",
    "ANALYZE chunks",
]


def load_embeddings(emb_dir: Path) -> tuple[list[str], np.ndarray]:
    ids: list[str] = []
    arrays = []
    for npy in sorted(emb_dir.glob("shard_*.npy")):
        if ".tmp" in npy.name:
            continue
        shard_ids = npy.with_suffix(".ids").read_text(encoding="utf-8").split("\n")[:-1]
        arr = np.load(npy)
        if arr.shape[0] != len(shard_ids):
            raise ValueError(f"{npy.name}: {arr.shape[0]} vectors but {len(shard_ids)} ids")
        ids += shard_ids
        arrays.append(arr)
    if not arrays:
        raise FileNotFoundError(f"no shard_*.npy files in {emb_dir}; run index/embed.py first")
    return ids, np.concatenate(arrays)


def iter_rows(chunks_path: Path, ids: list[str], vecs: np.ndarray):
    """Yield table rows, checking that chunks and embeddings line up one-to-one."""
    with chunks_path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= len(ids):
                return
            c = json.loads(line)
            if c["chunk_id"] != ids[i]:
                raise ValueError(f"row {i}: chunk {c['chunk_id']} but embedding for {ids[i]}; "
                                 "re-run index/embed.py on this chunks file")
            yield (c["chunk_id"], c["pmcid"], c["title"], c.get("license") or None, c["section"], c["section_path"],
                   c.get("label") or None, c["kind"], c["text"], c["n_words"], vecs[i])


def load(conn, chunks_path: Path, emb_dir: Path, recreate: bool = False, limit: int | None = None,
         log=print) -> dict:
    from pgvector.psycopg import register_vector

    ids, vecs = load_embeddings(emb_dir)
    if limit is not None:
        ids, vecs = ids[:limit], vecs[:limit]
    dims = vecs.shape[1]
    t0 = time.time()
    with conn.cursor() as cur:
        if recreate:
            cur.execute("DROP TABLE IF EXISTS chunks")
        cur.execute(schema_sql(dims))
    conn.commit()
    register_vector(conn)  # must happen before the cursor that copies vectors is created
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks")
        if cur.fetchone()[0]:
            raise RuntimeError("chunks table is not empty; use --recreate to rebuild it")
        cur.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")  # loading first, indexing after, is much faster
        with cur.copy(f"COPY chunks ({', '.join(COLUMNS)}) FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["text", "text", "text", "text", "text", "text[]", "text", "text", "text", "int4", "vector"])
            for n, row in enumerate(iter_rows(chunks_path, ids, vecs), 1):
                copy.write_row(row)
                if n % 20000 == 0:
                    log(f"  loaded {n:,}/{len(ids):,}")
        conn.commit()
        t_load = time.time() - t0
        log(f"  loaded {len(ids):,} rows in {t_load:.0f}s; building indexes (a few minutes for the full corpus)")
        for sql in INDEX_SQL:
            cur.execute(sql)
        conn.commit()
        cur.execute("SELECT count(*), count(DISTINCT pmcid) FROM chunks")
        rows, papers = cur.fetchone()
    return {"rows": rows, "papers": papers, "dimensions": dims,
            "load_seconds": round(t_load), "index_seconds": round(time.time() - t0 - t_load)}


def main() -> int:
    import psycopg

    s = settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chunks", type=Path, default=Path("data/processed/v1/chunks.jsonl"))
    p.add_argument("--embeddings", type=Path, default=Path(f"data/embeddings/v1/titan-v2-{s.embed_dims}"))
    p.add_argument("--recreate", action="store_true", help="drop and rebuild the chunks table")
    p.add_argument("--limit", type=int)
    args = p.parse_args()

    with psycopg.connect(s.pg_conninfo) as conn:
        summary = load(conn, args.chunks, args.embeddings, args.recreate, args.limit)
    print(json.dumps(summary, indent=2))
    if args.limit is None:
        from retrieval.bm25 import build

        print("building BM25 keyword index:", json.dumps(build(args.chunks)))
    else:
        print("--limit given: skipping the BM25 index (it must cover the same chunks as the table)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
