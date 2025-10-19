SYSTEM = (
"You are a helpful assistant. Answer the user's question using ONLY the provided context. "
"If the answer isn't in the context, say you don't know. Cite sources like [1], [2]."
)

def build_prompt(question: str, contexts: list[dict]) -> str:
    ctx_blocks = []
    for i, c in enumerate(contexts, start=1):
        src = c.get("source") or c.get("doc_id") or f"chunk_{i}"
        ctx_blocks.append(f"[{i}] ({src})\n{c['text']}")
    context_str = "\n\n".join(ctx_blocks)
    return (
        f"{SYSTEM}\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )