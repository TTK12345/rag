"""PDF loading and normalization helpers."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hash for a file."""
    file_hash = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            file_hash.update(chunk)
    return file_hash.hexdigest()


def normalize_text(text: str) -> str:
    """Normalize PDF extracted text by collapsing repeated whitespace."""
    compact = re.sub(r"[ \t]+", " ", text)
    compact = re.sub(r"\n{3,}", "\n\n", compact)
    return compact.strip()


def load_pdf_pages(file_path: str | Path, doc_id: str) -> list[Document]:
    """Load one PDF as page-level LangChain documents."""
    loader = PyPDFLoader(str(file_path))
    pages = loader.load()

    normalized_pages: list[Document] = []
    for page_doc in pages:
        text = normalize_text(page_doc.page_content)
        if not text:
            continue

        page_number = int(page_doc.metadata.get("page", 0)) + 1
        metadata = {
            "doc_id": doc_id,
            "source": str(file_path),
            "page": page_number,
        }
        normalized_pages.append(Document(page_content=text, metadata=metadata))
    return normalized_pages
