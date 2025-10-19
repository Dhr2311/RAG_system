import os, json, uuid
import numpy as np
import faiss

class DocStore:
    def __init__(self, dirpath: str):
        self.dir = dirpath
        os.makedirs(self.dir, exist_ok=True)
        self.docfile = os.path.join(self.dir, "docstore.jsonl")
        self.indexfile = os.path.join(self.dir, "faiss.index")
        self._index = None
        self._dim = None

    def load_index(self, dim: int):
        self._dim = dim
        if os.path.exists(self.indexfile):
            idx = faiss.read_index(self.indexfile)
            # Wrap in ID map if it's a plain flat index
            if not isinstance(idx, (faiss.IndexIDMap, faiss.IndexIDMap2)):
                self._index = faiss.IndexIDMap2(idx)
            else:
                self._index = idx
        else:
            base = faiss.IndexFlatIP(dim)          # cosine via L2-normalized vectors
            self._index = faiss.IndexIDMap2(base)  # <-- supports add_with_ids
        return self._index


    def save_index(self):
        faiss.write_index(self._index, self.indexfile)

    def _iter_docstore(self):
        if not os.path.exists(self.docfile):
            return []
        with open(self.docfile, "r", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    def add_embeddings(self, vecs: np.ndarray, metas: list[dict]):
        # Ensure float32 contiguous + normalize for cosine
        vecs = np.ascontiguousarray(vecs.astype("float32"))
        faiss.normalize_L2(vecs)

        # Always-safe IDs: start from current size and count up
        start = int(self._index.ntotal)
        ids = np.arange(start, start + len(vecs), dtype=np.int64)

        # Add to FAISS with IDs
        self._index.add_with_ids(vecs, ids)

        # Append metadata
        with open(self.docfile, "a", encoding="utf-8") as f:
            for i, meta in zip(ids, metas):
                f.write(json.dumps({"id": int(i), **meta}, ensure_ascii=False) + "\n")

        self.save_index()


    def search(self, qvec: np.ndarray, k: int):
        faiss.normalize_L2(qvec)
        D, I = self._index.search(qvec, k)
        hits = []
        meta_by_id = {r["id"]: r for r in self._iter_docstore()}
        for score, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            m = meta_by_id.get(int(idx))
            if m:
                hits.append({**m, "score": float(score)})
        return hits