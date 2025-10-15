# tools/rag_store.py
import os
import faiss
import json
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
from openai import OpenAI
import dotenv

dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMB_MODEL = "text-embedding-3-small"  # OpenAI embeddings model
EMB_DIM = 1536  # adjust if model differs; text-embedding-3-small uses 1536

client = OpenAI(api_key=OPENAI_API_KEY)

STORE_DIR = Path("rag_store")
INDEX_FILE = STORE_DIR / "faiss.index"
META_FILE = STORE_DIR / "meta.json"
VECS_FILE = STORE_DIR / "vectors.npy"

STORE_DIR.mkdir(parents=True, exist_ok=True)

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Get embeddings from OpenAI for a list of texts."""
    # chunk call if too many texts
    embeddings = []
    for i in range(0, len(texts), 16):
        batch = texts[i : i + 16]
        resp = client.embeddings.create(model=EMB_MODEL, input=batch)
        embeddings.extend([r.embedding for r in resp.data])
    return embeddings

class RAGStore:
    def __init__(self):
        self.meta = {"ids": [], "texts": [], "source": []}  # parallel arrays by index id
        self.index = None
        self._load()

    def _load(self):
        # load metadata
        if META_FILE.exists():
            with open(META_FILE, "r", encoding="utf-8") as f:
                self.meta = json.load(f)
        # load index
        if INDEX_FILE.exists():
            self.index = faiss.read_index(str(INDEX_FILE))
        elif VECS_FILE.exists():
            vecs = np.load(VECS_FILE)
            d = vecs.shape[1]
            self.index = faiss.IndexFlatIP(d)  # using inner product on normalized vectors
            # vectors must be normalized before index if using IP as cosine
            faiss.normalize_L2(vecs)
            self.index.add(vecs)
        else:
            self.index = None

    def _save(self, vecs: np.ndarray = None):
        # save meta
        with open(META_FILE, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
        # save vectors and faiss index
        if self.index is not None:
            faiss.write_index(self.index, str(INDEX_FILE))

    def add_texts(self, texts: List[str], sources: List[str] = None):
        """
        Add texts to the vector store.
        texts: list of strings (chunks)
        sources: list of same-length sources (e.g., "dbm_2025.xlsx:Sheet1")
        """
        if sources is None:
            sources = ["unknown"] * len(texts)
        embeddings = embed_texts(texts)
        vecs = np.array(embeddings).astype("float32")
        # normalize for cosine similarity using inner-product index
        faiss.normalize_L2(vecs)

        if self.index is None:
            d = vecs.shape[1]
            # Use IndexFlatIP (inner product) on normalized vectors => cosine similarity
            self.index = faiss.IndexFlatIP(d)

        self.index.add(vecs)

        # update metadata
        start_id = len(self.meta["ids"])
        for i, txt in enumerate(texts):
            self.meta["ids"].append(start_id + i)
            self.meta["texts"].append(txt)
            self.meta["source"].append(sources[i])
        # persist vectors and index
        self._save()
        # also save vectors array as convenient backup
        # gather all vectors if large: we won't store full vector array here to avoid memory issues
        return {"added": len(texts), "total": len(self.meta["ids"])}

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        emb = embed_texts([query])[0]
        qvec = np.array([emb]).astype("float32")
        faiss.normalize_L2(qvec)
        if self.index is None or self.index.ntotal == 0:
            return []
        D, I = self.index.search(qvec, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            results.append(
                {
                    "id": int(self.meta["ids"][idx]),
                    "score": float(score),
                    "text": self.meta["texts"][idx],
                    "source": self.meta["source"][idx],
                }
            )
        return results

    def status(self):
        return {"count": len(self.meta["ids"]), "index_exists": self.index is not None and self.index.ntotal > 0}
