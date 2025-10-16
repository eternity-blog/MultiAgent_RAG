# -*- coding: utf-8 -*-
"""
rag_retriever.py
健壮的 RAG Retriever 模块，适配项目目录结构:
processed_datasets/MedQA/
    - embeddings.npy
    - faiss_index_flat.index (可选，若存在则优先加载)
    - metadata.jsonl  (每行 JSON: {"id":..., "text":..., "snippet":..., "source":...})
    - id_to_snippet.json (可选)

接口:
    retrieve(query, top_k=5) -> list of dicts:
        {"id": int, "score": float, "text": str, "snippet": str, "source": str}
"""

from __future__ import annotations
import os
import json
from pathlib import Path
from typing import List, Dict, Optional
import threading

# lazy imports (to avoid heavy imports at module import if not used)
_faiss = None
_np = None
_STModel = None

# Configuration (可按需修改)
BASE_DIR = Path.cwd()  # or set to project root
PROCESSED_DIR = BASE_DIR / "processed_datasets" / "MedQA"
EMBEDDING_FPATH = PROCESSED_DIR / "embeddings.npy"
INDEX_FLAT_FPATH = PROCESSED_DIR / "faiss_index_flat.index"
METADATA_FPATH = PROCESSED_DIR / "metadata.jsonl"
ID_SNIPPET_FPATH = PROCESSED_DIR / "id_to_snippet.json"

# Internal singletons
_lock = threading.RLock()
_index = None
_embeddings = None
_chunks: Optional[List[str]] = None
_id_to_snippet = None
_dim = None
_embed_model = None
_index_type = None  # "flat" / "ivf" etc.

def _lazy_imports():
    global _faiss, _np, _STModel
    if _faiss is None or _np is None or _STModel is None:
        import faiss as _faiss_mod
        import numpy as _np_mod
        from sentence_transformers import SentenceTransformer as _STModelCls
        _faiss = _faiss_mod
        _np = _np_mod
        _STModel = _STModelCls

def _load_metadata():
    global _chunks, _id_to_snippet
    if _chunks is not None:
        return
    _chunks = []
    _id_to_snippet = {}
    if METADATA_FPATH.exists():
        with open(METADATA_FPATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    txt = rec.get("text", "")
                    _chunks.append(txt)
                    _id_to_snippet[str(rec.get("id", len(_chunks)-1))] = {
                        "snippet": rec.get("snippet", txt[:300].replace("\n", " ")),
                        "source": rec.get("source", "metadata.jsonl")
                    }
                except Exception:
                    # 如果 metadata.jsonl 的每行是纯文本，兼容处理
                    _chunks.append(line)
    else:
        # 尝试读取 id_to_snippet.json（如果存在）
        if ID_SNIPPET_FPATH.exists():
            try:
                with open(ID_SNIPPET_FPATH, "r", encoding="utf-8") as f:
                    tmp = json.load(f)
                # tmp 应该是 { "0": {"snippet": "...", "source":"..."} ... }
                # 不能恢复完整 text，但至少可以用 snippet
                for k, v in tmp.items():
                    _chunks.append(v.get("snippet",""))
                    _id_to_snippet[k] = {"snippet": v.get("snippet",""), "source": v.get("source","id_to_snippet")}
            except Exception:
                pass

    # 如果仍为空，尝试使用空占位，避免后续 index 越界
    if not _chunks:
        _chunks = []

def _load_embeddings():
    global _embeddings, _dim
    if _embeddings is not None:
        return
    _lazy_imports()
    if not EMBEDDING_FPATH.exists():
        raise FileNotFoundError(f"embeddings file not found at {EMBEDDING_FPATH}")
    _embeddings = _np.load(EMBEDDING_FPATH)
    if _embeddings.ndim != 2:
        raise ValueError("embeddings.npy should be 2-D (N x D)")
    _dim = int(_embeddings.shape[1])

def _build_or_load_index():
    """
    优先加载已存在的 index 文件；若不存在，则基于 embeddings.npy 构建 IndexFlatIP（并保存）。
    Returns:
        faiss.Index object
    """
    global _index, _index_type
    with _lock:
        if _index is not None:
            return _index
        _lazy_imports()
        _load_embeddings()
        # 如果已有 index 文件则加载
        if INDEX_FLAT_FPATH.exists():
            try:
                idx = _faiss.read_index(str(INDEX_FLAT_FPATH))
                _index = idx
                _index_type = "flat_file"
                return _index
            except Exception as e:
                # 若加载失败，继续尝试重新构建
                print(f"[rag_retriever] warning: failed to read existing index file: {e}. Will rebuild index from embeddings.")
        # 构建 IndexFlatIP（用 inner product + normalize 实现 cosine）
        emb = _embeddings.astype("float32").copy()
        _faiss.normalize_L2(emb)
        idx = _faiss.IndexFlatIP(_dim)
        idx.add(emb)
        # 保存索引文件（覆盖）
        try:
            _faiss.write_index(idx, str(INDEX_FLAT_FPATH))
        except Exception as e:
            print(f"[rag_retriever] warning: failed to write index to disk: {e}")
        _index = idx
        _index_type = "flat_in_memory"
        return _index

def _ensure_embed_model():
    global _embed_model
    if _embed_model is None:
        _lazy_imports()
        # 你可以把模型换成医学专用的 embedding model
        _embed_model = _STModel("all-MiniLM-L6-v2")

def retrieve(query: str, top_k: int = 5, return_score: bool = True) -> List[Dict]:
    """
    根据 query 检索 top_k 个片段。
    返回列表，元素为 dict:
        {
          "id": int,
          "score": float,   # inner product (cosine because vectors are normalized)
          "text": str,
          "snippet": str,
          "source": str
        }
    """
    if not isinstance(query, str) or not query.strip():
        return []

    _load_metadata()
    idx = _build_or_load_index()
    _ensure_embed_model()

    # encode query
    q_vec = _embed_model.encode([query], convert_to_numpy=True)
    q_vec = q_vec.astype("float32")
    _faiss.normalize_L2(q_vec)

    # search
    D_scores, I = idx.search(q_vec, top_k)
    results = []
    for score, i in zip(D_scores[0], I[0]):
        if i < 0:
            continue
        text = _chunks[i] if i < len(_chunks) else ""
        snippet = _id_to_snippet.get(str(i), {}).get("snippet", (text[:300].replace("\n"," ") if text else ""))
        source = _id_to_snippet.get(str(i), {}).get("source", "processed_datasets/MedQA")
        results.append({
            "id": int(i),
            "score": float(score) if return_score else None,
            "text": text,
            "snippet": snippet,
            "source": source
        })
    return results

# 便捷函数：把 retrieved list 拼成 prompt（可在 agent 中直接使用）
def make_rag_prompt(question: str, retrieved: List[Dict], instruction: Optional[str] = None, max_chars: int = 2000) -> str:
    if instruction is None:
        instruction = "Use the context below to answer the question. If the answer cannot be determined from the context, reply 'Insufficient information'."
    ctxs = []
    total = 0
    for i, r in enumerate(retrieved):
        txt = r.get("text","")
        if not txt:
            continue
        if total + len(txt) > max_chars:
            remaining = max_chars - total
            if remaining <= 0:
                break
            ctxs.append(f"[{i+1}] " + txt[:remaining])
            break
        ctxs.append(f"[{i+1}] " + txt)
        total += len(txt)
    ctx_block = "\n\n".join(ctxs)
    prompt = f"{instruction}\n\nContext:\n{ctx_block}\n\nQuestion: {question}\nAnswer:"
    return prompt

# Simple test if run as script
if __name__ == "__main__":
    q = "What causes carpal tunnel syndrome?"
    print("Testing retrieve for query:", q)
    out = retrieve(q, top_k=5)
    for i, r in enumerate(out):
        print(f"[{i+1}] id={r['id']}, score={r['score']:.4f}, snippet={r['snippet'][:200]}...")
    print("\nSample prompt:\n")
    print(make_rag_prompt(q, out, max_chars=1200))

