# -*- coding: utf-8 -*-
"""
rag_retriever.py
假设：向量数据库已构建完成，相关文件已存在
接口:
    retrieve(query, top_k=5) -> list of dicts:
        {"id": int, "score": float, "text": str, "snippet": str, "source": str}
"""

import os
import json
import logging
import threading
from pathlib import Path
from typing import List, Dict, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 固定配置 - 假设文件路径不会改变
_BASE_DIR = os.getcwd()
_PROCESSED_DIR = os.path.join(_BASE_DIR, "processed_datasets", "MedQA")
_EMBEDDING_FPATH = os.path.join(_PROCESSED_DIR, "embeddings.npy")
_INDEX_FPATH = os.path.join(_PROCESSED_DIR, "faiss_index_flat.index")
_METADATA_FPATH = os.path.join(_PROCESSED_DIR, "metadata.jsonl")
_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# 内部单例
_lock = threading.RLock() # 确保在多线程环境下的线程安全
_index = None
_embeddings = None
_records: List[Dict] = []
_chunks: List[str] = []
_embed_model = None

# 日志
logger = logging.getLogger("rag_retriever")
if not logger.handlers:
    ch = logging.StreamHandler()
    formatter = logging.Formatter("[%(levelname)s] %(asctime)s %(message)s")
    ch.setFormatter(formatter)
    logger.addHandler(ch)
logger.setLevel(logging.INFO)


def _load_metadata():
    """加载元数据"""
    global _records, _chunks
    if _records:
        return
        
    logger.info(f"Loading metadata from {_METADATA_FPATH}")
    with open(_METADATA_FPATH, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec.get("text", "")
            _records.append(rec)
            _chunks.append(text)


def _load_resources():
    """加载所有资源"""
    global _index, _embeddings, _embed_model
    
    with _lock:
        if _index is not None:
            return
            
        # 加载索引
        _index = faiss.read_index(str(_INDEX_FPATH))
        logger.info(f"Loaded FAISS index from {_INDEX_FPATH}")
        
        # 加载嵌入向量
        _embeddings = np.load(str(_EMBEDDING_FPATH))
        logger.info(f"Loaded embeddings from {_EMBEDDING_FPATH}")
        
        # 加载元数据
        _load_metadata()
        
        # 加载模型
        _embed_model = SentenceTransformer(_EMBEDDING_MODEL_NAME)
        logger.info(f"Loaded embedding model: {_EMBEDDING_MODEL_NAME}")
        
        # 简单验证
        if len(_chunks) != _embeddings.shape[0]:
            logger.warning(f"Metadata chunks ({len(_chunks)}) != embeddings rows ({_embeddings.shape[0]})")


def retrieve(query: str, top_k: int = 10) -> List[Dict]:
    """
    检索top_k个相关片段
    返回: [{"id": int, "score": float, "text": str, "snippet": str, "source": str}]
    """
    if not query.strip():
        return []
        
    _load_resources()

    # 编码查询
    q_vec = _embed_model.encode([query], convert_to_numpy=True)
    q_vec = q_vec.astype("float32")
    faiss.normalize_L2(q_vec)

    # 搜索
    scores, indices = _index.search(q_vec, top_k)
    
    # 构建结果
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(_chunks):
            continue
            
        record = _records[idx]
        text = _chunks[idx]
        snippet = record.get("snippet", text[:300].replace("\n", " "))
        source = record.get("source", "processed_datasets/MedQA")
        
        results.append({
            "id": int(idx),
            "score": float(score),
            "text": text,
            "snippet": snippet,
            "source": source,
        })
    
    return results


def make_rag_prompt(question: str, retrieved: List[Dict], 
                   instruction: Optional[str] = None, max_chars: int = 2000) -> str:
    """生成RAG提示"""
    if instruction is None:
        instruction = "Use the context below to answer the question. If unsure, reply 'Insufficient information'."
    
    contexts = []
    total_chars = 0
    
    for i, result in enumerate(retrieved):
        text = result.get("text", "")
        if not text:
            continue
            
        if total_chars + len(text) > max_chars:
            remaining = max_chars - total_chars
            if remaining > 0:
                contexts.append(f"[{i+1}] {text[:remaining]}")
            break
            
        contexts.append(f"[{i+1}] {text}")
        total_chars += len(text)
    
    context_block = "\n\n".join(contexts)
    
    return f"{instruction}\n\nContext:\n{context_block}\n\nQuestion: {question}\nAnswer:"


def health_info() -> Dict:
    """系统状态信息"""
    return {
        "processed_dir": str(_PROCESSED_DIR),
        "embeddings_loaded": _embeddings is not None,
        "metadata_loaded": len(_records) > 0,
        "index_loaded": _index is not None,
        "model_loaded": _embed_model is not None,
        "n_chunks": len(_chunks),
    }


# 简单测试
if __name__ == "__main__":
    logger.info("Running self test...")
    query = "What causes carpal tunnel syndrome?"
    
    try:
        results = retrieve(query, top_k=3)
        for i, r in enumerate(results):
            logger.info(f"[{i+1}] id={r['id']}, score={r['score']:.4f}")
            logger.info(f"    snippet: {r['snippet'][:100]}...")
        
        prompt = make_rag_prompt(query, results)
        logger.info("Sample prompt (first 500 chars):")
        logger.info(prompt[:500] + "..." if len(prompt) > 500 else prompt)
        
    except Exception as e:
        logger.error(f"Self test failed: {e}")