"""Runtime settings for the PDF RAG service."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="pdf-rag-qwen")

    data_dir: str = Field(default="data")
    upload_dir: str = Field(default="data/uploads")
    vector_dir: str = Field(default="data/chroma")
    metadata_db_path: str = Field(default="data/metadata.sqlite3")

    qwen_api_key: str = Field(default="", alias="QWEN_API_KEY")
    qwen_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="QWEN_BASE_URL",
    )
    qwen_llm_model: str = Field(default="qwen-plus", alias="QWEN_LLM_MODEL")
    qwen_embedding_model: str = Field(
        default="text-embedding-v3",
        alias="QWEN_EMBEDDING_MODEL",
    )
    qwen_rerank_model: str = Field(default="qwen3-rerank", alias="QWEN_RERANK_MODEL")
    embedding_batch_size: int = Field(default=10, alias="EMBEDDING_BATCH_SIZE")

    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP")

    dense_retrieval_k: int = Field(default=20, alias="DENSE_RETRIEVAL_K")
    sparse_retrieval_k: int = Field(default=20, alias="SPARSE_RETRIEVAL_K")
    rrf_k: int = Field(default=60, alias="RRF_K")
    rrf_fused_top_n: int = Field(default=30, alias="RRF_FUSED_TOP_N")
    final_top_k: int = Field(default=10, alias="FINAL_TOP_K")
    enable_qwen_rerank: bool = Field(default=True, alias="ENABLE_QWEN_RERANK")
    min_similarity: float = Field(default=0.2, alias="MIN_SIMILARITY")
    max_context_chars: int = Field(default=12000, alias="MAX_CONTEXT_CHARS")
    no_answer_text: str = Field(
        default="I do not have enough evidence in the retrieved context to answer confidently.",
        alias="NO_ANSWER_TEXT",
    )

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)

    @property
    def vector_path(self) -> Path:
        return Path(self.vector_dir)

    @property
    def metadata_db(self) -> Path:
        return Path(self.metadata_db_path)

    def ensure_directories(self) -> None:
        """Create required local directories if they do not exist."""
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.upload_path.mkdir(parents=True, exist_ok=True)
        self.vector_path.mkdir(parents=True, exist_ok=True)
        self.metadata_db.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
