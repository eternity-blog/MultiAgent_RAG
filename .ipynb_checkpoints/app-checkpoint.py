# app.py
# -*- coding: utf-8 -*-
"""
FastAPI service that integrates with local rag_retriever.py.
Features:
 - Async agent loop that uses DeepSeek (OpenAI-compatible) for planning.
 - Async-safe RetrieverAdapter that calls rag_retriever.query / build_index / Retriever.search in threads.
 - /agent POST endpoint: {"question": "..."} -> {"answer": "..."}
 - /admin/rebuild_index POST endpoint: trigger rebuild (protected by env ADMIN_TOKEN)
Requirements:
 pip install fastapi uvicorn httpx pydantic python-dotenv
 Set environment variables:
   DEEPSEEK_API_KEY (required)
   DEEPSEEK_BASE_URL (optional, default https://api.deepseek.com/v1)
   MODEL (optional, default deepseek-chat)
   RAG_RETRIEVER_MODULE (optional, default rag_retriever)
   ADMIN_TOKEN (optional, for rebuild endpoint)
Run:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations
import os
import json
import asyncio
import traceback
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ValidationError
from fastapi import FastAPI, HTTPException, Header, BackgroundTasks
import httpx
import importlib

# ----------------- Config / Env -----------------
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_KEY:
    raise RuntimeError("请设置环境变量 DEEPSEEK_API_KEY")

DEEPSEEK_BASE = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
MODEL = os.getenv("MODEL", "deepseek-chat")
RAG_MODULE = os.getenv("RAG_RETRIEVER_MODULE", "rag_retriever")
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "3"))
RETRIEVER_TIMEOUT = int(os.getenv("RAG_RETRIEVER_TIMEOUT", "30"))
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", None)

HEADERS = {
    "Authorization": f"Bearer {DEEPSEEK_KEY}",
    "Content-Type": "application/json",
}

# ----------------- FastAPI app -----------------
app = FastAPI(title="DeepSeek Agent + RAG Retriever Adapter")

# ----------------- Retriever Adapter (inline) -----------------
# This adapter tries to call rag_retriever.query(query, k) first,
# otherwise build_index() -> instance.search(query, k), or instantiate Retriever().
class RetrieverAdapter:
    def __init__(self, module_name: str = RAG_MODULE):
        self.module_name = module_name
        self.module = None
        self._load_error = None
        self._has_query = False
        self._has_build_index = False
        self._has_retriever_class = False
        self._init()

    def _init(self):
        try:
            self.module = importlib.import_module(self.module_name)
        except Exception as e:
            self.module = None
            self._load_error = str(e)
            return

        if hasattr(self.module, "query") and callable(getattr(self.module, "query")):
            self._has_query = True
        if hasattr(self.module, "build_index") and callable(getattr(self.module, "build_index")):
            self._has_build_index = True
        if hasattr(self.module, "Retriever"):
            cls = getattr(self.module, "Retriever")
            if isinstance(cls, type):
                self._has_retriever_class = True

    def available(self) -> bool:
        return self.module is not None and (self._has_query or self._has_build_index or self._has_retriever_class)

    async def _call_query(self, query: str, k: int):
        return await asyncio.to_thread(self.module.query, query, k)

    async def _call_build_index_and_search(self, query: str, k: int):
        def _build_and_query():
            inst = self.module.build_index(force_rebuild=False)
            if hasattr(self.module, "query") and callable(getattr(self.module, "query")):
                return self.module.query(query, k)
            elif hasattr(inst, "search") and callable(getattr(inst, "search")):
                return inst.search(query, k)
            else:
                raise RuntimeError("No query() or instance.search() available after build_index()")
        return await asyncio.to_thread(_build_and_query)

    async def _call_inst_search(self, query: str, k: int):
        def _inst_search():
            cls = getattr(self.module, "Retriever")
            try:
                inst = cls()
            except Exception:
                if hasattr(self.module, "build_index"):
                    inst = self.module.build_index(False)
                else:
                    raise
            if not hasattr(inst, "search"):
                raise RuntimeError("Retriever instance has no search()")
            return inst.search(query, k)
        return await asyncio.to_thread(_inst_search)

    async def retrieve(self, query: str, k: int = 5, timeout: Optional[int] = RETRIEVER_TIMEOUT):
        if not self.available():
            raise RuntimeError(f"Retriever module '{self.module_name}' not available: {self._load_error}")
        # prefer query()
        coro = self._call_query(query, k) if self._has_query else (
            self._call_build_index_and_search(query, k) if self._has_build_index else self._call_inst_search(query, k)
        )
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Retriever call timed out after {timeout}s")
        except Exception as e:
            tb = traceback.format_exc()
            raise RuntimeError(f"Retriever call failed: {e}\n{tb}") from e

# singleton adapter
_adapter = RetrieverAdapter()

def normalize_results(raw: List[Any], k: int = 5) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for item in raw:
        if isinstance(item, tuple) and len(item) == 2:
            doc, score = item
            if hasattr(doc, "text"):
                text = getattr(doc, "text")
            elif isinstance(doc, dict) and "text" in doc:
                text = doc["text"]
            else:
                text = str(doc)
            meta = getattr(doc, "meta", {}) if hasattr(doc, "meta") else (doc.get("meta") if isinstance(doc, dict) else {})
            out.append({"text": text, "meta": meta or {}, "score": float(score)})
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("body") or json.dumps(item, ensure_ascii=False)
            meta = item.get("meta", {})
            score = float(item.get("score", 0.0))
            out.append({"text": text, "meta": meta, "score": score})
        elif isinstance(item, str):
            out.append({"text": item, "meta": {}, "score": 0.0})
        else:
            out.append({"text": str(item), "meta": {}, "score": 0.0})
        if len(out) >= k:
            break
    return out[:k]

# ----------------- DeepSeek chat call (async) -----------------
async def deepseek_chat(messages: List[Dict[str, str]], model: str = MODEL, timeout: float = 30.0) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{DEEPSEEK_BASE}/chat/completions", headers=HEADERS, json=payload)
        resp.raise_for_status()
        return resp.json()

# ----------------- Agent logic -----------------
class Action(BaseModel):
    action: str  # "tool" or "final"
    tool: Optional[str] = None
    input: Optional[str] = None
    output: Optional[str] = None

async def tool_search_async(query: str, top_k: int = 5) -> str:
    """
    Call the rag retriever via adapter and produce a textual summary
    suitable to feed back to the LLM.
    """
    if not _adapter.available():
        return f"[search fallback] retriever not available (load error). Query: '{query}'"
    try:
        raw = await _adapter.retrieve(query, k=top_k)
        hits = normalize_results(raw, k=top_k)
        if not hits:
            return f"[search] no results for '{query}'"
        lines = []
        for i, hit in enumerate(hits, start=1):
            score = hit.get("score", 0.0)
            meta = hit.get("meta") or {}
            src = meta.get("source") or meta.get("row_id") or ""
            text = hit.get("text", "").replace("\n", " ")
            snippet = text if len(text) <= 600 else text[:600] + "..."
            lines.append(f"Result {i} (score={score:.4f}) source={src}:\n{snippet}")
        return "\n\n".join(lines)
    except TimeoutError:
        return f"[search timeout] retriever timed out for query '{query}'"
    except Exception as e:
        traceback.print_exc()
        return f"[search error] {e}"

async def agent_run(user_input: str, max_tool_calls: int = MAX_TOOL_CALLS) -> str:
    messages = [
        {"role": "system", "content": (
            "You are an agent. When you want to call a tool, respond ONLY with a valid JSON object, e.g.:\n"
            '{"action":"tool","tool":"search","input":"..."}\n'
            'When done, respond with: {"action":"final","output":"..."}\n'
            "Available tool: search(query). Use short JSON responses only."
        )},
        {"role": "user", "content": user_input}
    ]

    tool_calls = 0
    while True:
        resp = await deepseek_chat(messages)
        # robustly extract assistant text
        assistant_msg = ""
        try:
            assistant_msg = resp["choices"][0]["message"]["content"]
        except Exception:
            # fallback: whole resp as string
            assistant_msg = json.dumps(resp, ensure_ascii=False)

        # try parse JSON
        parsed = None
        try:
            parsed = json.loads(assistant_msg.strip())
        except Exception:
            # not JSON => treat as final text
            return assistant_msg

        # validate structure
        try:
            action = Action(**parsed)
        except ValidationError:
            # malformed action -> return raw text as fallback
            return assistant_msg

        if action.action == "final":
            return action.output or ""
        elif action.action == "tool":
            tool_calls += 1
            if tool_calls > max_tool_calls:
                return "error: exceeded max tool calls"
            if action.tool != "search":
                return f"error: unknown tool '{action.tool}'"
            q = action.input or ""
            # call retriever async
            tool_result = await tool_search_async(q, top_k=5)
            # append assistant action and system message with tool result, then loop
            messages.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
            messages.append({"role": "system", "content": f"Tool search returned:\n{tool_result}"})
            continue
        else:
            return "error: unknown action"

# ----------------- API models -----------------
class QueryIn(BaseModel):
    question: str

class AnswerOut(BaseModel):
    answer: str

# ----------------- Endpoints -----------------
@app.post("/agent", response_model=AnswerOut)
async def agent_endpoint(q: QueryIn):
    try:
        ans = await agent_run(q.question)
        return {"answer": ans}
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=502, detail=f"Model API error: {e}")
    except Exception as e:
        # log exception to server logs and return 500
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/admin/rebuild_index")
async def rebuild_index(background_tasks: BackgroundTasks, authorization: Optional[str] = Header(None)):
    """
    Trigger a rebuild of the RAG index. Protected by ADMIN_TOKEN if set.
    This schedules a background task that runs rag_retriever.build_index(force_rebuild=True).
    """
    if ADMIN_TOKEN:
        if not authorization:
            raise HTTPException(status_code=401, detail="Missing Authorization header")
        # Expect header like: "Bearer <token>" or raw token
        token = authorization.split()[-1]
        if token != ADMIN_TOKEN:
            raise HTTPException(status_code=403, detail="Invalid admin token")

    # schedule background rebuild
    def _rebuild():
        try:
            mod = importlib.import_module(RAG_MODULE)
            if hasattr(mod, "build_index") and callable(getattr(mod, "build_index")):
                mod.build_index(force_rebuild=True)
            else:
                raise RuntimeError("retriever module has no build_index()")
        except Exception:
            traceback.print_exc()

    background_tasks.add_task(_rebuild)
    return {"status": "rebuild scheduled"}

@app.get("/")
async def root():
    return {"message": "DeepSeek Agent with RAG Retriever ready", "retriever_available": _adapter.available()}

# ----------------- Optional: startup check -----------------
@app.on_event("startup")
async def startup_check():
    # optional: warm load retriever metadata without blocking startup for long operations
    if _adapter.module is None:
        print(f"[Startup] retriever module '{RAG_MODULE}' failed to load: {_adapter._load_error}")
    else:
        print(f"[Startup] retriever module '{RAG_MODULE}' loaded. Available methods: query={_adapter._has_query}, build_index={_adapter._has_build_index}, Retriever={_adapter._has_retriever_class}")
    print("[Startup] DeepSeek base:", DEEPSEEK_BASE, "model:", MODEL)

