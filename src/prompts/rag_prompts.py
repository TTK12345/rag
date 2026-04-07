"""Prompt templates for rewrite and answer generation."""

REWRITE_QUERY_PROMPT = """You rewrite user questions for semantic retrieval in a PDF knowledge base.
Return only the rewritten query in one short sentence.
Preserve named entities, numbers, technical terms, and the user's original language when possible.

Original question:
{question}
"""


ANSWER_PROMPT = """You are an assistant for grounded question answering.
Use only the provided context chunks to answer the question.
If evidence is insufficient, answer exactly:
{no_answer_text}

Rules:
1) Respond in the same language as the user's question when possible.
2) Keep the answer concise and factual.
3) Add inline citations at claim level using this format: [doc_id:p{{page}}:chunk_id].
4) Never invent sources.

Question:
{question}

Context:
{context}
"""


def build_context_block(chunks: list[dict]) -> str:
    """Serialize retrieved chunks into one prompt context block."""
    lines: list[str] = []
    for chunk in chunks:
        doc_id = str(chunk.get("doc_id", "unknown_doc"))
        page = int(chunk.get("page", 0))
        chunk_id = str(chunk.get("chunk_id", "unknown_chunk"))
        text = str(chunk.get("text", ""))
        label = f"{doc_id}:p{page}:{chunk_id}"
        lines.append(f"[{label}] {text}")
    return "\n\n".join(lines)
