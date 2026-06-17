from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_config
from app.tutor_agent.utils.json_utils import load_json
from data_pipeline.extract_helpers import load_dotenv_file


def _load_items(context_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    if not context_dir.exists():
        return items

    for path in sorted(context_dir.glob("*.json")):
        data = load_json(path)
        raw_items = data.get("items", []) if isinstance(data, dict) else data
        if not isinstance(raw_items, list):
            continue
        for item in raw_items:
            if isinstance(item, dict):
                items.append(item)

    return items


def _pages_to_metadata_value(pages: Any) -> str:
    if isinstance(pages, list):
        return ",".join(str(page) for page in pages)
    return str(pages or "")


def build_retrieval_text(item: dict[str, Any]) -> str:
    parts = [
        f"Thema: {item.get('topic_name', '')}",
        f"Titel: {item.get('title', '')}",
        f"Typ: {item.get('type', '')}",
        f"Text: {item.get('text', '')}",
    ]

    if item.get("formula"):
        parts.append(f"Formel: {item['formula']}")

    symbols = item.get("symbols")
    if isinstance(symbols, list) and symbols:
        parts.append(f"Symbole: {json.dumps(symbols, ensure_ascii=False)}")

    conditions = item.get("conditions")
    if isinstance(conditions, list) and conditions:
        parts.append("Bedingungen: " + "; ".join(str(x) for x in conditions))

    examples = item.get("examples")
    if isinstance(examples, list) and examples:
        parts.append("Beispiele: " + "; ".join(str(x) for x in examples))

    if item.get("visual_description"):
        parts.append(f"Visualisierung: {item['visual_description']}")

    return "\n".join(part for part in parts if part.strip())


def ingest_course_context(context_dir: Path | None = None) -> int:
    load_dotenv_file(PROJECT_ROOT / ".env")
    cfg = get_config()

    if not cfg.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY ist für Chroma-Ingestion erforderlich.")

    context_dir = context_dir or cfg.data_dir / "concepts"
    items = _load_items(context_dir)
    if not items:
        return 0

    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_openai import OpenAIEmbeddings

    embeddings = OpenAIEmbeddings(
        model=cfg.openai_embedding_model,
        api_key=cfg.openai_api_key,
    )
    vectorstore = Chroma(
        collection_name=cfg.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=str(cfg.chroma_dir),
    )

    documents = [
        Document(
            page_content=build_retrieval_text(item),
            metadata={
                "id": str(item.get("id", "")),
                "type": str(item.get("type", "")),
                "topic_id": str(item.get("topic_id", "")),
                "topic_name": str(item.get("topic_name", "")),
                "title": str(item.get("title", "")),
                "course_id": str(item.get("course_id", "stochastik_m1_4")),
                "document_id": str(item.get("document_id", "")),
                "verified": bool(item.get("verified", False)),
                "pages": _pages_to_metadata_value(item.get("pages", [])),
            },
        )
        for item in items
    ]

    vectorstore.add_documents(documents)
    persist = getattr(vectorstore, "persist", None)
    if callable(persist):
        persist()
    return len(documents)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest course_context JSONs into ChromaDB.")
    parser.add_argument("--context-dir", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    context_dir = Path(args.context_dir) if args.context_dir else None
    if context_dir and not context_dir.is_absolute():
        context_dir = PROJECT_ROOT / context_dir
    count = ingest_course_context(context_dir=context_dir)
    print(f"Ingested {count} course context items.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
