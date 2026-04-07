"""Document indexing pipeline for chunks and vectors."""

from __future__ import annotations

from dataclasses import dataclass

from src.config.settings import Settings
from src.ingest.chunker import chunk_to_document, split_into_chunks
from src.ingest.pdf_loader import load_pdf_pages
from src.storage.metadata_store import MetadataStore
from src.storage.vector_store import VectorStore


@dataclass(slots=True)
class IndexingResult:
    """Summary produced by one indexing run."""

    doc_id: str
    total_chunks: int
    upserted_chunks: int
    skipped_chunks: int
    deleted_chunks: int
    status: str


class DocumentIndexer:
    """Index a PDF document with deterministic chunk upsert policy."""

    def __init__(
        self,
        settings: Settings,
        metadata_store: MetadataStore,
        vector_store: VectorStore,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self.vector_store = vector_store

    def index_document(self, doc_id: str, force: bool = False) -> IndexingResult:
        """Parse, chunk, embed, and upsert one document."""
        document = self.metadata_store.get_document(doc_id)
        if not document:
            raise KeyError(f"Unknown doc_id: {doc_id}")

        pages = load_pdf_pages(document["file_path"], doc_id=doc_id)
        chunks = split_into_chunks(pages, settings=self.settings)

        new_chunk_ids = {chunk.chunk_id for chunk in chunks}
        existing_hash_map = self.metadata_store.get_chunk_hash_map(doc_id)
        existing_chunk_ids = set(existing_hash_map.keys())

        if force:
            upsert_chunks = chunks
        else:
            upsert_chunks = [
                chunk
                for chunk in chunks
                if existing_hash_map.get(chunk.chunk_id) != chunk.content_hash
            ]
        skipped_chunks = len(chunks) - len(upsert_chunks)

        deleted_chunk_ids = sorted(existing_chunk_ids - new_chunk_ids)
        self.vector_store.delete(deleted_chunk_ids)
        self.metadata_store.delete_chunks(deleted_chunk_ids)

        if upsert_chunks:
            documents = [chunk_to_document(chunk) for chunk in upsert_chunks]
            ids = [chunk.chunk_id for chunk in upsert_chunks]
            self.vector_store.upsert_documents(documents=documents, ids=ids)
            self.metadata_store.upsert_chunks(upsert_chunks)

        status = "indexed" if chunks else "empty"
        self.metadata_store.set_document_status(doc_id, status)

        return IndexingResult(
            doc_id=doc_id,
            total_chunks=len(chunks),
            upserted_chunks=len(upsert_chunks),
            skipped_chunks=skipped_chunks,
            deleted_chunks=len(deleted_chunk_ids),
            status=status,
        )
