from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils.json_utils import load_json

_METADATA_KEYS = ("id", "type", "topic_id", "topic_name", "title",
                  "course_id", "document_id", "pages", "verified", "_source")


class RetrievalStore:
    def __init__(
        self,
        context_dir: str | Path | None = None,
        chroma_dir: str | Path | None = None,
        collection_name: str = "course_context",
        embedding_model: str = "text-embedding-3-small",
        api_key: str | None = None,
        use_chroma: bool = True,
    ):
        self.context_dir     = Path(context_dir) if context_dir else None
        self.chroma_dir      = Path(chroma_dir) if chroma_dir else None
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.api_key         = api_key
        self.use_chroma      = use_chroma
        self._items: list[dict[str, Any]] | None = None
        self._vectorstore: Any | None = None
        self._chroma_failed  = False


    def search(self, query: str, topic_id: str | None = None, k: int = 3) -> list[dict[str, Any]]:
        return self._search_chroma(query, topic_id, k) or self._search_lexical(query, topic_id, k)


    def _load_items(self) -> list[dict[str, Any]]:
        if self._items is not None:
            return self._items

        items: list[dict[str, Any]] = []
        if self.context_dir and self.context_dir.exists():
            for path in sorted(self.context_dir.glob("*.json")):
                data = load_json(path)
                raw  = data.get("items", []) if isinstance(data, dict) else data
                if isinstance(raw, list):
                    items.extend(
                        {**item, "_source": path.name, "_index": i}
                        for i, item in enumerate(raw)
                        if isinstance(item, dict)
                    )

        self._items = items
        return items


    def _ensure_vectorstore(self) -> Any | None:
        if self._vectorstore is not None:
            return self._vectorstore
        if not (self.use_chroma and self.chroma_dir and self.api_key
                and self.chroma_dir.exists() and not self._chroma_failed):
            return None
        try:
            from langchain_chroma import Chroma
            from langchain_openai import OpenAIEmbeddings
            self._vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=OpenAIEmbeddings(
                    model=self.embedding_model, api_key=self.api_key
                ),
                persist_directory=str(self.chroma_dir),
            )
            return self._vectorstore
        except Exception:
            self._chroma_failed = True
            return None

    def _search_chroma(self, query: str, topic_id: str | None, k: int) -> list[dict[str, Any]]:
        vs = self._ensure_vectorstore()
        if vs is None or not query.strip():
            return []
        try:
            docs = vs.similarity_search(
                query, k=k,
                filter={"topic_id": str(topic_id)} if topic_id else None,
            )
        except Exception:
            return []
        return [self._doc_to_result(doc) for doc in docs[:k]]

    def _doc_to_result(self, doc: Any) -> dict[str, Any]:
        meta     = dict(getattr(doc, "metadata", {}) or {})
        topic_id = meta.get("topic_id")
        return {
            "id":       str(meta.get("id") or meta.get("document_id") or ""),
            "text":     str(getattr(doc, "page_content", "") or "").strip(),
            "metadata": meta,
            "source":   "chroma",
            "topic_id": str(topic_id) if topic_id is not None else None,
        }


    def _item_text(self, item: dict[str, Any]) -> str:
        parts = [item.get(k, "") for k in ("title", "text", "formula", "topic_name", "type")]
        parts += [str(e) for e in item.get("examples", []) if isinstance(item.get("examples"), list)]
        return "\n".join(str(p) for p in parts if p)

    def _item_to_result(self, item: dict[str, Any]) -> dict[str, Any]:
        topic_id = item.get("topic_id")
        return {
            "id":       str(item.get("id") or ""),
            "text":     self._item_text(item),
            "metadata": {k: item[k] for k in _METADATA_KEYS if k in item},
            "source":   "course_context_json",
            "topic_id": str(topic_id) if topic_id else None,
        }

    def _search_lexical(self, query: str, topic_id: str | None, k: int) -> list[dict[str, Any]]:
        terms = set(query.lower().split())
        scored = (
            (sum(1 for t in terms if t in self._item_text(item).lower()), item)
            for item in self._load_items()
            if not topic_id or str(item.get("topic_id") or "") == str(topic_id)
        )
        top = sorted(
            ((s, item) for s, item in scored if s > 0),
            key=lambda x: x[0], reverse=True,
        )[:k]
        return [self._item_to_result(item) for _, item in top]
