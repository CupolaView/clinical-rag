"""Embed every chunk with Amazon Titan Text Embeddings v2 on Bedrock.

Reads data/processed/v1/chunks.jsonl and writes the vectors in shards:

    <out>/shard_00000.npy    float32 array, one row per chunk (normalised, so cosine = dot product)
    <out>/shard_00000.ids    the chunk_ids of those rows, one per line, in the same order
    <out>/embeddings.json    model, dimensions, chunk count, tokens used, estimated cost

Re-running is safe: shards already on disk with matching ids are skipped, so an
interrupted run (or a throttling storm) just carries on. Embedding the corpus is paid
once per corpus version; everything later reads these files.

    python index/embed.py --limit 200                  # trial: first 200 chunks, about a cent
    python index/embed.py                              # full corpus
    python index/embed.py --s3 s3://gaurav-mlops-us-west-2/clinical-rag/embeddings/v1/titan-v2-1024
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from index.config import bedrock_runtime, settings  # noqa: E402

# Titan Text Embeddings v2 on-demand price, USD per 1,000 input tokens. Check the Bedrock
# pricing page for your region; this is only used to print an estimate.
PRICE_PER_1K_TOKENS = 0.00002
MAX_CHARS = 25_000  # Titan v2 accepts up to 8,192 tokens; this keeps dense tables safely under it
# Bedrock errors that are worth retrying. Throttling is already retried by botocore; these are not.
RETRYABLE = ("ModelErrorException", "ModelTimeoutException", "ServiceUnavailableException",
             "InternalServerException", "ThrottlingException", "ModelNotReadyException")
MAX_TRIES = 6


class TitanEmbedder:
    def __init__(self, client, model_id: str, dims: int):
        self.client, self.model_id, self.dims = client, model_id, dims

    sleep = staticmethod(time.sleep)  # replaced in tests

    def _call(self, text: str) -> tuple[list[float], int]:
        body = json.dumps({"inputText": text[:MAX_CHARS], "dimensions": self.dims, "normalize": True})
        resp = self.client.invoke_model(modelId=self.model_id, body=body,
                                        contentType="application/json", accept="application/json")
        out = json.loads(resp["body"].read())
        return out["embedding"], int(out.get("inputTextTokenCount", 0))

    def embed(self, text: str) -> tuple[list[float], int]:
        """Embed one text, retrying transient Bedrock errors with exponential backoff (1, 2, 4, 8, 16 s)."""
        for attempt in range(1, MAX_TRIES + 1):
            try:
                return self._call(text)
            except Exception as e:  # noqa: BLE001 - botocore error classes are generated at runtime
                code = getattr(e, "response", {}).get("Error", {}).get("Code") or type(e).__name__
                if code not in RETRYABLE or attempt == MAX_TRIES:
                    raise
                self.sleep(2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def embed_many(self, texts: list[str], workers: int = 8, ids: list[str] | None = None) -> tuple[np.ndarray, int]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.embed, t) for t in texts]
            results = []
            for i, f in enumerate(futures):  # keeps input order
                try:
                    results.append(f.result())
                except Exception as e:
                    who = ids[i] if ids else f"text #{i}"
                    raise RuntimeError(f"embedding failed for {who} after {MAX_TRIES} tries: {e}. "
                                       "Finished shards are saved; re-run the same command to resume.") from e
        vecs = np.asarray([r[0] for r in results], dtype=np.float32)
        return vecs, sum(r[1] for r in results)


def iter_chunks(path: Path, limit: int | None = None):
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                return
            c = json.loads(line)
            yield c["chunk_id"], c["embed_text"]


def shard_paths(out: Path, n: int) -> tuple[Path, Path]:
    return out / f"shard_{n:05d}.npy", out / f"shard_{n:05d}.ids"


def shard_done(out: Path, n: int, ids: list[str], dims: int) -> bool:
    npy, idf = shard_paths(out, n)
    if not (npy.exists() and idf.exists()):
        return False
    if idf.read_text(encoding="utf-8").split("\n")[:-1] != ids:
        return False
    return np.load(npy, mmap_mode="r").shape == (len(ids), dims)


def embed_corpus(chunks: Path, out: Path, embedder: TitanEmbedder, shard_size: int = 2000,
                 workers: int = 8, limit: int | None = None, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    items = list(iter_chunks(chunks, limit))
    n_shards = (len(items) + shard_size - 1) // shard_size
    tokens = skipped = 0
    t0 = time.time()
    for n in range(n_shards):
        part = items[n * shard_size:(n + 1) * shard_size]
        ids = [cid for cid, _ in part]
        if shard_done(out, n, ids, embedder.dims):
            skipped += 1
            continue
        vecs, used = embedder.embed_many([t for _, t in part], workers, ids)
        npy, idf = shard_paths(out, n)
        np.save(npy.with_suffix(".tmp.npy"), vecs)
        npy.with_suffix(".tmp.npy").replace(npy)
        idf.write_text("\n".join(ids) + "\n", encoding="utf-8")
        tokens += used
        done = n + 1 - skipped
        rate = (time.time() - t0) / max(done, 1)
        log(f"  shard {n + 1}/{n_shards}  {len(part)} chunks  {used:,} tokens  "
            f"~{rate * (n_shards - n - 1) / 60:.0f} min left")

    meta_path = out / "embeddings.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"tokens_total": 0}
    meta.update({
        "model_id": embedder.model_id, "dimensions": embedder.dims, "normalized": True,
        "chunks_file": str(chunks), "chunks": len(items), "shards": n_shards, "shard_size": shard_size,
        "tokens_total": meta.get("tokens_total", 0) + tokens,
    })
    meta["estimated_cost_usd"] = round(meta["tokens_total"] / 1000 * PRICE_PER_1K_TOKENS, 4)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"shards": n_shards, "skipped": skipped, "tokens_this_run": tokens,
            "minutes": round((time.time() - t0) / 60, 1), "estimated_cost_usd_total": meta["estimated_cost_usd"]}


def upload_to_s3(out: Path, uri: str, profile: str | None, region: str) -> int:
    import boto3

    bucket, _, prefix = uri.removeprefix("s3://").partition("/")
    s3 = boto3.Session(profile_name=profile, region_name=region).client("s3")
    files = sorted(p for p in out.iterdir() if p.suffix in (".npy", ".ids", ".json") and ".tmp" not in p.name)
    for p in files:
        s3.upload_file(str(p), bucket, f"{prefix.strip('/')}/{p.name}")
    return len(files)


def main() -> int:
    s = settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chunks", type=Path, default=Path("data/processed/v1/chunks.jsonl"))
    p.add_argument("--out", type=Path, default=Path(f"data/embeddings/v1/titan-v2-{s.embed_dims}"))
    p.add_argument("--limit", type=int, help="only the first N chunks (trial run)")
    p.add_argument("--shard-size", type=int, default=2000)
    p.add_argument("--workers", type=int, default=8, help="parallel Bedrock calls; lower it if throttled a lot")
    p.add_argument("--s3", help="also upload the shards to this s3://bucket/prefix when done")
    args = p.parse_args()

    embedder = TitanEmbedder(bedrock_runtime(s), s.embed_model_id, s.embed_dims)
    print(f"embedding {args.chunks} with {s.embed_model_id} ({s.embed_dims} dims, {s.aws_region}) -> {args.out}")
    summary = embed_corpus(args.chunks, args.out, embedder, args.shard_size, args.workers, args.limit)
    print(json.dumps(summary, indent=2))
    if args.s3:
        print(f"uploaded {upload_to_s3(args.out, args.s3, s.aws_profile, s.aws_region)} files to {args.s3}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
