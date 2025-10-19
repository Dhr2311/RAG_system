from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from .models import IngestRequest, QueryRequest, QueryResponse
from .settings import settings
from .rag import RAGPipeline
from .chunk import chunk_text

app = FastAPI(title="RAG Mini")

# Root: send people to Swagger
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs", status_code=307)

# Lazy-init so startup doesn't block on model downloads
_pipeline: RAGPipeline | None = None

def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    try:
        p = get_pipeline()
        return {"ready": True, "dim": p.dim}
    except Exception as e:
        return {"ready": False, "error": str(e)}

@app.post("/ingest")
def ingest(req: IngestRequest):
    pipeline = get_pipeline()
    docs = []
    for d in req.docs:
        parts = chunk_text(d.text, size=settings.CHUNK_SIZE, overlap=settings.CHUNK_OVERLAP)
        for i, p in enumerate(parts):
            docs.append({"id": d.id, "text": p, "source": d.source})
    if not docs:
        return {"status": "no_docs"}
    pipeline.ingest(docs)
    return {"status": "ok", "chunks_added": len(docs)}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    pipeline = get_pipeline()
    answer, hits = pipeline.answer(req.query, k=req.top_k or settings.TOP_K)
    sources = [{
        "source": h.get("source"),
        "doc_id": h.get("doc_id"),
        "score": h["score"],
        "snippet": h["text"][:300]
    } for h in hits]
    return QueryResponse(answer=answer, sources=sources)