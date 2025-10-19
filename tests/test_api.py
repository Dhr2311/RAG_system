import json
from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)

def test_ingest_and_query():
    # Ingest two small docs
    r = client.post("/ingest", json={
        "docs": [
            {"id": "doc1", "source": "notes1", "text": "RAG combines retrieval with generation."},
            {"id": "doc2", "source": "notes2", "text": "Cosine similarity compares normalized vectors."}
        ]
    })
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Query
    r2 = client.post("/query", json={"query": "What is RAG?", "top_k": 2})
    assert r2.status_code == 200
    data = r2.json()
    assert "answer" in data
    assert len(data["sources"]) > 0