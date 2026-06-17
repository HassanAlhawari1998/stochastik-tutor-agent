from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    openai_api_key: str | None
    openai_model: str
    openai_embedding_model: str
    data_dir: Path
    chroma_dir: Path
    chroma_collection_name: str
    llm_temperature: float
    eval_logging_enabled: bool
    eval_log_path: Path


def _path_from_env(name: str, default: str) -> Path:
    value = os.getenv(name, default)
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@lru_cache(maxsize=1)
def get_config() -> Config:
    load_dotenv(PROJECT_ROOT / ".env")

    return Config(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o"),
        openai_embedding_model=os.getenv(
            "OPENAI_EMBEDDING_MODEL",
            "text-embedding-3-small",
        ),
        data_dir=_path_from_env("DATA_DIR", "data"),
        chroma_dir=_path_from_env("CHROMA_DIR", "data/chroma"),
        chroma_collection_name=os.getenv("CHROMA_COLLECTION_NAME", "course_context"),
        llm_temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.2")),
        eval_logging_enabled=os.getenv("EVAL_LOGGING", "1").strip().lower()
        not in {"0", "false", "no", "off"},
        eval_log_path=_path_from_env("EVAL_LOG_PATH", "experiments/results_raw.jsonl"),
    )


def make_chat_model():
    cfg = get_config()

    if not cfg.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY fehlt in der Umgebung oder .env.")

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=cfg.openai_model,
        api_key=cfg.openai_api_key,
        temperature=cfg.llm_temperature,
    )
