from pydantic import BaseModel, Field
from typing import List, Optional

class IngestDoc(BaseModel):
    id: Optional[str] = None
    text: str
    source: Optional[str] = None

class IngestRequest(BaseModel):
    docs: List[IngestDoc] = Field(default_factory=list)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 4

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]