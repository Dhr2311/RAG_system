from sentence_transformers import SentenceTransformer
from transformers import pipeline
from transformers import pipeline as hf_pipeline
import numpy as np
import requests
from .settings import settings
from .store import DocStore
from .prompts import build_prompt


class RAGPipeline:
    def __init__(self):
        self.embed = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.dim = self.embed.get_sentence_embedding_dimension()
        self.store = DocStore(settings.INDEX_DIR)
        self.index = self.store.load_index(self.dim)
        self._llm = None

        if settings.LLM_BACKEND == "transformers":
            self.llm = pipeline(
                "text-generation",
                model=settings.LLM_MODEL,
                device_map="auto",
                torch_dtype="auto"
            )
        else:
            self.llm = None # resolved at call time for other backends

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = self.embed.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vecs.astype("float32")

    def ingest(self, docs: list[dict]):
        # docs: [{"id": "...", "text": "...", "source": "..."}]
        texts = [d["text"] for d in docs]
        vecs = self.embed_texts(texts)
        metas = []
        for d in docs:
            metas.append({
                "doc_id": d.get("id"),
                "text": d["text"],
                "source": d.get("source"),
            })
        self.store.add_embeddings(vecs, metas)

    def retrieve(self, query: str, k: int):
        qvec = self.embed_texts([query])
        return self.store.search(qvec, k)

    def _generate_transformers(self, prompt: str) -> str:
        self._ensure_llm()
        out = self._llm(
            prompt,
            max_new_tokens=settings.MAX_NEW_TOKENS
        )[0]
        # flan-t5 returns {'generated_text': '...'} for text2text-generation
        return out.get("generated_text", "").strip()

    def _generate_ollama(self, prompt: str) -> str:
    
        r = requests.post(
                f"{settings.OLLAMA_URL}/api/generate",
                json={"model": "llama3", "prompt": prompt, "stream": False,
                "options": {"temperature": settings.TEMPERATURE}}
        )
        r.raise_for_status()
        return r.json()["response"].strip()

    def generate(self, question: str, contexts: list[dict]):
        prompt = build_prompt(question, contexts)
        if settings.LLM_BACKEND == "transformers":
            return self._generate_transformers(prompt)
        elif settings.LLM_BACKEND == "ollama":
            return self._generate_ollama(prompt)
        else:
            raise ValueError("Unknown LLM_BACKEND")

    def answer(self, question: str, k: int):
        hits = self.retrieve(question, k)
        answer = self.generate(question, hits)
        return answer, hits
    def _ensure_llm(self):
        if self._llm is not None:
            return
        if settings.LLM_BACKEND == "transformers":
            self._llm = hf_pipeline(
                settings.LLM_TASK,                # <-- use the task
                model=settings.LLM_MODEL,
                device_map="auto",
                torch_dtype="auto"
            )
        elif settings.LLM_BACKEND == "ollama":
            self._llm = "ollama"
        else:
            raise ValueError("Unknown LLM_BACKEND")