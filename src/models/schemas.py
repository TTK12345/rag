"""Pydantic schemas used by API and domain layers."""

from datetime import datetime

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Result of document upload."""

    doc_id: str
    filename: str
    file_hash: str
    uploaded_at: datetime


class DocumentSummary(BaseModel):
    """Document summary for list endpoint."""

    doc_id: str
    filename: str
    file_hash: str
    status: str
    uploaded_at: datetime
    updated_at: datetime
    chunk_count: int


class DocumentListResponse(BaseModel):
    """List of uploaded documents."""

    documents: list[DocumentSummary]


class IndexResponse(BaseModel):
    """Result of document indexing."""

    doc_id: str
    total_chunks: int
    upserted_chunks: int
    skipped_chunks: int
    deleted_chunks: int
    status: str
    already_indexed: bool = False
    forced: bool = False
    message: str | None = None


class QARequest(BaseModel):
    """Question-answer request payload."""

    question: str = Field(min_length=3, description="User question in English or Chinese.")
    doc_ids: list[str] | None = Field(
        default=None,
        description="Optional scope to one or multiple indexed documents.",
    )
    return_debug: bool = Field(default=False)


class Citation(BaseModel):
    """Structured citation attached to final answer."""

    doc_id: str
    page: int
    chunk_id: str
    score: float | None = None
    preview: str


class QADebug(BaseModel):
    """Optional retrieval diagnostics."""

    rewritten_query: str
    dense_hits: int
    sparse_hits: int
    fused_hits: int
    reranked_hits: int
    selected_chunk_ids: list[str]
    scores: dict[str, float]
    mmr_hits: int | None = None


class QAResponse(BaseModel):
    """Question-answer response payload."""

    answer: str
    citations: list[Citation]
    debug: QADebug | None = None


class ChunkView(BaseModel):
    """Chunk metadata returned by inspection endpoint."""

    chunk_id: str
    doc_id: str
    page: int
    char_start: int
    char_end: int
    section_hint: str
    content_hash: str
    text: str


class ChunkListResponse(BaseModel):
    """Chunk list response."""

    doc_id: str
    chunks: list[ChunkView]
