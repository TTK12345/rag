"""Chunking logic for page-level PDF documents."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.settings import Settings
from src.ingest.pdf_loader import normalize_text


@dataclass(slots=True)
class ChunkRecord:
    """Chunk payload persisted to metadata and vector stores."""

    chunk_id: str
    doc_id: str
    page: int
    char_start: int
    char_end: int
    section_hint: str
    content_hash: str
    text: str


def _make_chunk_id(doc_id: str, page: int, char_start: int, text: str) -> str:
    payload = f"{doc_id}:{page}:{char_start}:{text}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return digest[:32]


def _section_hint(text: str, limit: int = 96) -> str:
    first_line = text.splitlines()[0] if text.splitlines() else text
    clean = first_line.strip().replace("\t", " ")
    return clean[:limit]


def split_into_chunks(pages: list[Document], settings: Settings) -> list[ChunkRecord]:
    """Split normalized page documents into deterministic chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    split_docs = splitter.split_documents(pages)

    chunks: list[ChunkRecord] = []
    for doc in split_docs:
        text = normalize_text(doc.page_content)
        if not text:
            continue

        doc_id = str(doc.metadata["doc_id"])
        page = int(doc.metadata.get("page", 0))
        char_start = int(doc.metadata.get("start_index", 0))
        char_end = char_start + len(text)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        chunk_id = _make_chunk_id(doc_id, page, char_start, text)

        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                page=page,
                char_start=char_start,
                char_end=char_end,
                section_hint=_section_hint(text),
                content_hash=content_hash,
                text=text,
            )
        )
    return chunks


def chunk_to_document(chunk: ChunkRecord) -> Document:
    """Convert ChunkRecord to LangChain Document for vector indexing."""
    metadata = {
        "doc_id": chunk.doc_id,
        "page": chunk.page,
        "chunk_id": chunk.chunk_id,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "section_hint": chunk.section_hint,
        "content_hash": chunk.content_hash,
    }
    return Document(page_content=chunk.text, metadata=metadata)
