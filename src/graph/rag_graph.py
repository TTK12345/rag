"""LangGraph workflow for RAG question answering."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config.settings import Settings
from src.prompts.rag_prompts import ANSWER_PROMPT, REWRITE_QUERY_PROMPT, build_context_block
from src.retrieval.retriever import RAGRetriever


class RAGState(TypedDict, total=False):
    """Graph state container."""

    question: str
    doc_ids: list[str] | None
    return_debug: bool
    rewritten_query: str
    retrieved_chunks: list[dict]
    retrieval_debug: dict[str, Any]
    answer: str
    citations: list[dict]


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content).strip()


class RAGGraph:
    """Compile and execute a LangGraph-based RAG workflow."""

    def __init__(
        self,
        settings: Settings,
        retriever: RAGRetriever,
        llm: object,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self._graph = self._build_graph()

    def _rewrite_query(self, state: RAGState) -> RAGState:
        prompt = REWRITE_QUERY_PROMPT.format(question=state["question"])
        response = self.llm.invoke([{"role": "user", "content": prompt}])
        rewritten = _extract_text(response.content)
        return {"rewritten_query": rewritten or state["question"]}

    def _retrieve(self, state: RAGState) -> RAGState:
        query = state.get("rewritten_query") or state["question"]
        output = self.retriever.retrieve(query=query, doc_ids=state.get("doc_ids"))
        debug = {
            "rewritten_query": query,
            "dense_hits": output.dense_hits,
            "sparse_hits": output.sparse_hits,
            "fused_hits": output.fused_hits,
            "reranked_hits": output.reranked_hits,
            "mmr_hits": None,
            "selected_chunk_ids": [chunk["chunk_id"] for chunk in output.chunks],
            "scores": output.score_map,
        }
        return {"retrieved_chunks": output.chunks, "retrieval_debug": debug}

    def _generate(self, state: RAGState) -> RAGState:
        chunks = state.get("retrieved_chunks", [])
        if not chunks:
            return {"answer": self.settings.no_answer_text, "citations": []}

        context_chunks: list[dict] = []
        context_size = 0
        for chunk in chunks:
            chunk_len = len(chunk["text"])
            if context_size + chunk_len > self.settings.max_context_chars:
                break
            context_chunks.append(chunk)
            context_size += chunk_len

        if not context_chunks:
            return {"answer": self.settings.no_answer_text, "citations": []}

        prompt = ANSWER_PROMPT.format(
            question=state["question"],
            no_answer_text=self.settings.no_answer_text,
            context=build_context_block(context_chunks),
        )
        response = self.llm.invoke([{"role": "user", "content": prompt}])
        answer = _extract_text(response.content)

        citations = [
            {
                "doc_id": str(chunk.get("doc_id", "unknown_doc")),
                "page": int(chunk.get("page", 0)),
                "chunk_id": str(chunk.get("chunk_id", "unknown_chunk")),
                "score": round(float(chunk.get("score", 0.0)), 4),
                "preview": str(chunk.get("text", ""))[:180],
            }
            for chunk in context_chunks
        ]
        return {
            "answer": answer or self.settings.no_answer_text,
            "citations": citations,
        }

    def _build_graph(self):
        workflow = StateGraph(RAGState)
        workflow.add_node("rewrite", self._rewrite_query)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("generate", self._generate)

        workflow.add_edge(START, "rewrite")
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        return workflow.compile()

    def answer(
        self,
        question: str,
        doc_ids: list[str] | None = None,
        return_debug: bool = False,
    ) -> dict[str, Any]:
        """Run the graph end-to-end for one QA request."""
        state: RAGState = {
            "question": question,
            "doc_ids": doc_ids,
            "return_debug": return_debug,
        }
        result = self._graph.invoke(state)
        payload = {
            "answer": result["answer"],
            "citations": result.get("citations", []),
        }
        if return_debug:
            payload["debug"] = result.get("retrieval_debug")
        return payload
