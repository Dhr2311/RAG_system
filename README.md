# RAG Mini

A minimal Retrieval-Augmented Generation service with two endpoints:
- `POST /ingest` — chunk + embed and store in FAISS.
- `POST /query` — retrieve top-k and answer with a local LLM.


Commands to run the pipeline without docker
```
conda create -n RAGpipeline python=3.10 
conda activate RAGpipeline
python -m venv .venv && source .venv/bin/activate 
pip install -r requirements.txt 
uvicorn app.api:app --reload

```

Commands to run the pipeline with docker
```
docker compose up --build

```

Open: http://127.0.0.1:8000

Example POST/ingest :
```
{
  "docs": [
    {
      "id": "doc1",
      "source": "ai_notes.txt",
      "text": "Retrieval-Augmented Generation (RAG) combines a retriever that fetches relevant documents with a generator that produces an answer using that context. It improves factual accuracy in LLM responses."
    },
    {
      "id": "doc2",
      "source": "embeddings.txt",
      "text": "Embeddings are numerical representations of text. They allow semantic similarity search using cosine similarity or Euclidean distance."
    },
    {
      "id": "doc3",
      "source": "vector_db.txt",
      "text": "FAISS is a vector database developed by Meta AI. It efficiently stores and retrieves embeddings for large-scale similarity search."
    }
  ]
}
```

Example POST/query:
```
{
  "query": "What is Retrieval-Augmented Generation?",
  "top_k": 2
}
```
