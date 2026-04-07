"""FastAPI entrypoint for the PDF RAG service."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config.settings import Settings, get_settings
from src.graph.rag_graph import RAGGraph
from src.ingest.indexer import DocumentIndexer
from src.ingest.pdf_loader import sha256_file
from src.models.schemas import (
    ChunkListResponse,
    ChunkView,
    DocumentListResponse,
    DocumentSummary,
    IndexResponse,
    QARequest,
    QAResponse,
    UploadResponse,
)
from src.providers.qwen import build_chat_model, build_embedding_model, build_reranker
from src.retrieval.retriever import RAGRetriever
from src.storage.metadata_store import MetadataStore
from src.storage.vector_store import VectorStore


class ServiceContainer:
    """Lazy service container to avoid heavy startup failures."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.metadata_store = MetadataStore(settings.metadata_db)
        self._vector_store: VectorStore | None = None
        self._indexer: DocumentIndexer | None = None
        self._retriever: RAGRetriever | None = None
        self._graph: RAGGraph | None = None

    def _get_vector_store(self) -> VectorStore:
        if self._vector_store is None:
            embeddings = build_embedding_model(self.settings)
            self._vector_store = VectorStore(
                persist_directory=str(self.settings.vector_path),
                embedding_model=embeddings,
            )
        return self._vector_store

    def get_indexer(self) -> DocumentIndexer:
        if self._indexer is None:
            self._indexer = DocumentIndexer(
                settings=self.settings,
                metadata_store=self.metadata_store,
                vector_store=self._get_vector_store(),
            )
        return self._indexer

    def get_retriever(self) -> RAGRetriever:
        if self._retriever is None:
            reranker = build_reranker(self.settings)
            self._retriever = RAGRetriever(
                settings=self.settings,
                vector_store=self._get_vector_store(),
                metadata_store=self.metadata_store,
                reranker=reranker,
            )
        return self._retriever

    def get_graph(self) -> RAGGraph:
        if self._graph is None:
            chat_model = build_chat_model(self.settings)
            self._graph = RAGGraph(
                settings=self.settings,
                retriever=self.get_retriever(),
                llm=chat_model,
            )
        return self._graph


settings = get_settings()
services = ServiceContainer(settings)
app = FastAPI(title=settings.app_name)
frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the built-in frontend page."""
    return FileResponse(frontend_dir / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe endpoint."""
    return {"status": "ok"}


@app.get("/documents", response_model=DocumentListResponse)
def list_documents() -> DocumentListResponse:
    """Return all uploaded documents for frontend selection."""
    rows = services.metadata_store.list_documents()
    documents = [DocumentSummary(**row) for row in rows]
    return DocumentListResponse(documents=documents)


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Upload a PDF and register metadata."""
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    doc_id = uuid4().hex
    target_path = settings.upload_path / f"{doc_id}.pdf"
    _write_upload(file=file, target_path=target_path)

    file_hash = sha256_file(target_path)
    services.metadata_store.upsert_document(
        doc_id=doc_id,
        filename=filename,
        file_path=str(target_path),
        file_hash=file_hash,
        status="uploaded",
    )

    return UploadResponse(
        doc_id=doc_id,
        filename=filename,
        file_hash=file_hash,
        uploaded_at=datetime.now(UTC),
    )


@app.post("/documents/{doc_id}/index", response_model=IndexResponse)
def index_document(doc_id: str, force: bool = False) -> IndexResponse:
    """Index one uploaded document."""
    doc = services.metadata_store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"doc_id not found: {doc_id}")

    chunk_count = services.metadata_store.count_chunks(doc_id)
    if not force and doc.get("status") == "indexed" and chunk_count > 0:
        return IndexResponse(
            doc_id=doc_id,
            total_chunks=chunk_count,
            upserted_chunks=0,
            skipped_chunks=chunk_count,
            deleted_chunks=0,
            status="indexed",
            already_indexed=True,
            forced=False,
            message="Document already indexed. Use force=true to rebuild.",
        )

    services.metadata_store.set_document_status(doc_id, "indexing")
    try:
        result = services.get_indexer().index_document(doc_id, force=force)
    except ValueError as exc:
        services.metadata_store.set_document_status(doc_id, "index_failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        services.metadata_store.set_document_status(doc_id, "index_failed")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    return IndexResponse(
        doc_id=result.doc_id,
        total_chunks=result.total_chunks,
        upserted_chunks=result.upserted_chunks,
        skipped_chunks=result.skipped_chunks,
        deleted_chunks=result.deleted_chunks,
        status=result.status,
        already_indexed=False,
        forced=force,
        message="Indexing completed successfully.",
    )


@app.post("/qa", response_model=QAResponse)
def ask_question(payload: QARequest) -> QAResponse:
    """Answer question from indexed chunks with citations."""
    if payload.doc_ids:
        unknown_docs = [
            doc_id
            for doc_id in payload.doc_ids
            if services.metadata_store.get_document(doc_id) is None
        ]
        if unknown_docs:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown doc_ids: {', '.join(unknown_docs)}",
            )

    try:
        result = services.get_graph().answer(
            question=payload.question,
            doc_ids=payload.doc_ids,
            return_debug=payload.return_debug,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"QA failed: {exc}") from exc

    return QAResponse(**result)


@app.get("/documents/{doc_id}/chunks", response_model=ChunkListResponse)
def list_chunks(doc_id: str) -> ChunkListResponse:
    """Inspect persisted chunks for one document."""
    doc = services.metadata_store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"doc_id not found: {doc_id}")

    chunks = [ChunkView(**row) for row in services.metadata_store.list_chunks(doc_id)]
    return ChunkListResponse(doc_id=doc_id, chunks=chunks)


def _write_upload(file: UploadFile, target_path: Path) -> None:
    """Persist uploaded PDF content to local disk."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("wb") as handle:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
