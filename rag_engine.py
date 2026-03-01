"""
rag_engine.py — Hybrid RAG Engine
───────────────────────────────────
Three retrieval signals fused via Reciprocal Rank Fusion (RRF):

  1. Vector search  — FAISS (IndexFlatIP) + BAAI/bge-small-en-v1.5 embeddings
                      (query prefix "Represent this sentence for searching relevant passages:")
                      Cosine similarity via L2-normalised inner product — no C++ compiler needed
  2. BM25 search    — rank_bm25 over enriched section text (exact legal terms)
  3. Direct match   — regex finds "1798.XXX" section IDs in the prompt

Final top-3 sections are returned as LLM context.
"""

import re
import numpy as np
import faiss
from typing import List, Dict, Tuple

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from pdf_parser import load_chunks

# ── Constants ─────────────────────────────────────────────────────────────────
EMBED_MODEL      = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TOP_K_EACH       = 5       # results per retrieval method
FINAL_TOP_K      = 3       # sections passed to LLM
RRF_K            = 60      # standard RRF constant (higher = smoother ranking)


class HybridRAGEngine:
    def __init__(self, pdf_path: str = None):
        self.chunks: List[Dict] = []
        self._embed_model: SentenceTransformer = None
        self._faiss_index: faiss.IndexFlatIP = None   # inner product on L2-normed vecs = cosine sim
        self._bm25: BM25Okapi = None
        self._bm25_corpus: List[List[str]] = []
        self._ready = False
        self._build(pdf_path)

    # ── Builders ──────────────────────────────────────────────────────────────

    def _build(self, pdf_path: str):
        print("[RAG] Loading CCPA sections …")
        self.chunks = load_chunks(pdf_path)
        print(f"[RAG] {len(self.chunks)} sections loaded")
        self._build_faiss_index()
        self._build_bm25()
        self._ready = True
        print("[RAG] All indexes ready ✓")

    def _build_faiss_index(self):
        print(f"[RAG] Loading embedding model {EMBED_MODEL} …")
        self._embed_model = SentenceTransformer(EMBED_MODEL)

        doc_texts = []
        for c in self.chunks:
            doc = (
                f"Section {c['section_id']}: {c['title']}\n"
                f"Keywords: {', '.join(c['keywords'])}\n"
                f"Violation triggers: {', '.join(c['violation_triggers'])}\n"
                f"{c['full_text'][:800]}"
            )
            doc_texts.append(doc)

        print(f"[RAG] Encoding {len(doc_texts)} documents for FAISS …")
        embeddings = self._embed_model.encode(
            doc_texts, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)   # FAISS requires float32

        dim = embeddings.shape[1]
        self._faiss_index = faiss.IndexFlatIP(dim)   # Inner Product (= cosine on L2-normed vecs)
        self._faiss_index.add(embeddings)
        print(f"[RAG] FAISS index ready ✓  vectors={self._faiss_index.ntotal}  dim={dim}")

    def _build_bm25(self):
        print("[RAG] Building BM25 index …")
        for c in self.chunks:
            combined = (
                f"{c['title']} {' '.join(c['keywords'])} "
                f"{' '.join(c['violation_triggers'])} {c['full_text']}"
            ).lower()
            self._bm25_corpus.append(re.findall(r'\b\w+\b', combined))
        self._bm25 = BM25Okapi(self._bm25_corpus)
        print("[RAG] BM25 ready ✓")

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def _vector_search(self, query: str) -> List[Tuple[str, float]]:
        try:
            prefixed = BGE_QUERY_PREFIX + query
            q_emb = self._embed_model.encode(
                [prefixed], normalize_embeddings=True, show_progress_bar=False
            ).astype(np.float32)

            k = min(TOP_K_EACH, self._faiss_index.ntotal)
            scores, indices = self._faiss_index.search(q_emb, k)
            # scores[0] are cosine similarities (higher = more similar)
            return [
                (self.chunks[idx]["section_id"], float(scores[0][rank]))
                for rank, idx in enumerate(indices[0])
                if idx != -1
            ]
        except Exception as e:
            print(f"[RAG] vector_search error: {e}")
            return []

    def _bm25_search(self, query: str) -> List[Tuple[str, float]]:
        try:
            tokens = re.findall(r'\b\w+\b', query.lower())
            scores = self._bm25.get_scores(tokens)
            ranked = sorted(
                [(self.chunks[i]["section_id"], float(scores[i])) for i in range(len(scores))],
                key=lambda x: x[1], reverse=True
            )
            return ranked[:TOP_K_EACH]
        except Exception as e:
            print(f"[RAG] bm25_search error: {e}")
            return []

    def _direct_match(self, query: str) -> List[Tuple[str, float]]:
        found = re.findall(r'1798\.\d+(?:\.\d+)?', query)
        valid = {c["section_id"] for c in self.chunks}
        return [(sid, 1.0) for sid in found if sid in valid]

    def _rrf(self, lists: List[List[Tuple[str, float]]]) -> List[Tuple[str, float]]:
        scores: Dict[str, float] = {}
        for lst in lists:
            for rank, (sid, _) in enumerate(lst, start=1):
                scores[sid] = scores.get(sid, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = FINAL_TOP_K) -> List[Dict]:
        if not self._ready:
            raise RuntimeError("RAG engine not initialised")
        vec    = self._vector_search(query)
        bm25   = self._bm25_search(query)
        direct = self._direct_match(query)
        fused  = self._rrf([r for r in [vec, bm25, direct] if r])
        id_map = {c["section_id"]: c for c in self.chunks}
        results = []
        for sid, score in fused[:top_k]:
            if sid in id_map:
                chunk = id_map[sid].copy()
                chunk["rrf_score"] = round(score, 5)
                results.append(chunk)
        print(f"[RAG] Retrieved {len(results)} sections:")
        for r in results:
            print(f"  → {r['section_label']}  rrf={r['rrf_score']}")
        return results

    def format_for_llm(self, chunks: List[Dict]) -> str:
        if not chunks:
            return "No relevant sections retrieved."
        parts = []
        for c in chunks:
            parts.append(
                f"=== {c['section_label']}: {c['title']} ===\n"
                f"{c['full_text'][:1200]}\n"
                f"[Violation triggers: {', '.join(c['violation_triggers'])}]"
            )
        return "\n\n".join(parts)
