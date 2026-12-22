"""Settings shared by the index, retrieval and eval scripts.

Values come from environment variables, falling back to a .env file in the repo root
(see .env.example). Nothing here is secret except PGPASSWORD, and .env is git-ignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path = REPO / ".env") -> None:
    """Minimal .env reader: KEY=value lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    aws_region: str
    aws_profile: str | None
    embed_model_id: str
    embed_dims: int
    pg_conninfo: str
    llm_model_id: str = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    llm_price_in_per_m: float = 1.0    # USD per million input tokens (Claude Haiku 4.5)
    llm_price_out_per_m: float = 5.0   # USD per million output tokens
    rerank_model_id: str = "cohere.rerank-v3-5:0"


def settings() -> Settings:
    load_dotenv()
    env = os.environ.get
    conninfo = " ".join(
        f"{k}={v}" for k, v in {
            "host": env("PGHOST") or "localhost",
            "port": env("PGPORT") or "5432",
            "dbname": env("PGDATABASE") or "clinical_rag",
            "user": env("PGUSER") or "rag",
            "password": env("PGPASSWORD") or "",
        }.items() if v
    )
    return Settings(
        aws_region=env("AWS_REGION") or "us-west-2",
        aws_profile=env("AWS_PROFILE") or None,
        embed_model_id=env("BEDROCK_EMBED_MODEL_ID") or "amazon.titan-embed-text-v2:0",
        embed_dims=int(env("EMBED_DIMENSIONS") or 1024),
        pg_conninfo=conninfo,
        llm_model_id=env("BEDROCK_LLM_MODEL_ID") or "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_price_in_per_m=float(env("LLM_PRICE_IN_PER_M") or 1.0),
        llm_price_out_per_m=float(env("LLM_PRICE_OUT_PER_M") or 5.0),
        rerank_model_id=env("BEDROCK_RERANK_MODEL_ID") or "cohere.rerank-v3-5:0",
    )


def bedrock_runtime(s: Settings):
    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=s.aws_profile, region_name=s.aws_region)
    # adaptive retries back off automatically when Bedrock throttles
    return session.client("bedrock-runtime", config=Config(
        retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=32, read_timeout=60))
