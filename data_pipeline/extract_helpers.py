"""Shared technical helpers for PDF extraction scripts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from app.tutor_agent.utils.json_utils import write_json


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str, root: Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else root / resolved


def load_dotenv_file(path: Path) -> None:

    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text

    data = response.model_dump() if hasattr(response, "model_dump") else response
    output_parts: list[str] = []
    for output in data.get("output", []) if isinstance(data, dict) else []:
        for content in output.get("content", []):
            if isinstance(content, dict):
                value = content.get("text") or content.get("output_text")
                if isinstance(value, str):
                    output_parts.append(value)
    return "\n".join(output_parts).strip()


def call_openai_for_pdf(
    pdf_path: Path,
    prompt_text: str,
    model: str,
    reasoning_effort: str,
) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Das Paket 'openai' ist nicht installiert. Installiere die Projekt-Abhaengigkeiten neu."
        ) from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY fehlt in Umgebung oder .env.")

    client = OpenAI(api_key=api_key)
    with pdf_path.open("rb") as file_handle:
        uploaded = client.files.create(file=file_handle, purpose="user_data")

    response = client.responses.create(
        model=model,
        reasoning={"effort": reasoning_effort},
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt_text},
                    {"type": "input_file", "file_id": uploaded.id},
                ],
            }
        ],
        text={"format": {"type": "json_object"}},
    )
    text = response_text(response)
    if not text:
        raise RuntimeError("OpenAI-Antwort enthaelt keinen Text.")
    return text


def save_raw(raw_text: str, raw_path: Path) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(raw_text, encoding="utf-8")
