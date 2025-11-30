# core/base_agent.py
import time
import logging
import json
from typing import List, Dict

# from .client import DeepSeekClient
from .local_client import BaseLLMClient
from .models import AgentResponse, ErrorSeverity
from config import SYSTEM_CONFIG
from utils import DIMENSION_PROMPTS

from rag_retriever import retrieve

logger = logging.getLogger("BaseMedicalAgent")


class BaseMedicalAgent:
    """
    def __init__(self, deepseek_client: DeepSeekClient, agent_name: str, category: str):
        self.client = deepseek_client
        self.agent_name = agent_name
        self.category = category
    """
    
    def __init__(self, llm_client: BaseLLMClient, agent_name: str, category: str):
        self.client = llm_client
        self.agent_name = agent_name
        self.category = category

    
    def _generate_sub_queries(self, original_query: str, options: Dict[str, str], temperature: float) -> List[str]:

        dimension_prompt = DIMENSION_PROMPTS.get(
            self.category,
            "Generate 2-3 specific medical sub-queries relevant to this medical question."
        )

        system_prompt = f"""You are a medical query specialist for the {self.category} dimension. Generate 2-3 specific, focused sub-queries that will help analyze the original multiple-choice question from your specialized perspective.

{dimension_prompt}

Provide ONLY a JSON array of sub-queries, no additional text."""

        user_prompt = f"""
[ORIGINAL QUESTION]
{original_query}

[AVAILABLE OPTIONS]
{chr(10).join([f"{key}. {value}" for key, value in options.items()])}

Generate 2-3 specific sub-queries for the {self.category} dimension."""

        try:
            response, _ = self.client.chat_completion([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ], temperature=temperature)

            # 尝试解析 JSON 数组
            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1
            if start_idx != -1 and end_idx != 0:
                json_str = response[start_idx:end_idx]
                sub_queries = json.loads(json_str)
                if isinstance(sub_queries, list) and len(sub_queries) >= 1:
                    return sub_queries[:3]  # 最多返回3个

            # JSON 解析失败 -> 备用解析
            lines = [line.strip().strip('"- ') for line in response.split('\n') if line.strip()]
            valid_queries = [line for line in lines if len(line) > 10 and '?' in line]
            if valid_queries:
                return valid_queries[:3]

            # 最后返回默认候选
            return [
                f"{self.category} analysis of {original_query[:70]}...",
                f"Clinical {self.category} considerations for this case"
            ]

        except Exception as e:
            logger.warning(f"{self.agent_name} 子查询生成失败: {e}, 使用备用查询")
            return [
                f"{self.category} aspects of {original_query[:70]}...",
                f"Clinical {self.category} evaluation"
            ]

    
    def _process_dimension_analysis(self, original_query: str, options: Dict[str, str], temperature: float = 0.25) -> AgentResponse:
        start_time = time.time()

        try:
            logger.info(f"{self.agent_name} 生成子查询（维度：{self.category}）...")
            sub_queries = self._generate_sub_queries(original_query, options, temperature=temperature)
            logger.info(f"{self.agent_name} 生成 {len(sub_queries)} 个子查询: {sub_queries}")

            if not sub_queries:
                return AgentResponse(
                    success=False,
                    data={},
                    error="子查询生成失败或为空",
                    error_severity=ErrorSeverity.MEDIUM,
                    metadata={"agent": self.agent_name}
                )


            sub_query_doc_info = []
            all_retrieved_docs = []

            for sub_query in sub_queries:
                try:
                    retrieved_docs = retrieve(sub_query, top_k=SYSTEM_CONFIG.MAX_RETRIEVAL) or []
                except Exception as e:
                    logger.error(f"{self.agent_name} 子查询 '{sub_query}' 文档检索失败: {e}")
                    retrieved_docs = []

                # 构建简略文档条目，适合返回和快速展示
                docs_brief = []
                for doc in retrieved_docs:
                    # 保证字段存在并具备合理类型
                    doc_id = doc.get("id", "unknown")
                    try:
                        score = float(doc.get("score", 0.0))
                    except Exception:
                        score = 0.0
                    text = doc.get("text", "") or ""
                    text_preview = text[:200] + "..." if len(text) > 200 else text
                    source = doc.get("source", "unknown")

                    docs_brief.append({
                        "id": doc_id,
                        "score": score,
                        "text": text_preview,
                        "source": source
                    })

                sub_query_doc_info.append({
                    "sub_query": sub_query,
                    "doc_count": len(docs_brief),
                    "docs": docs_brief
                })

                all_retrieved_docs.extend(retrieved_docs)

                logger.info(f"{self.agent_name} 为子查询 '{sub_query[:80]}...' 检索到 {len(docs_brief)} 个文档")


            deduped_sorted_docs = self._dedupe_and_sort_docs(sub_query_doc_info)

            processing_time = time.time() - start_time

            result_data = {
                "original_query": original_query,
                "category": self.category,
                "generated_sub_queries": sub_queries,
                "sub_query_doc_info": sub_query_doc_info,
                "total_retrieved_docs": sum(info.get("doc_count", 0) for info in sub_query_doc_info),
                "deduped_sorted_docs": deduped_sorted_docs,
            }

            logger.info(
                f"{self.agent_name} 维度处理完成，子查询数: {len(sub_queries)}, 检索到文档总数: {result_data['total_retrieved_docs']}, "
                f"去重后文档数: {len(deduped_sorted_docs)}, 耗时 {processing_time:.2f}s"
            )

            return AgentResponse(
                success=True,
                data=result_data,
                metadata={
                    "agent": self.agent_name,
                    "processing_time": processing_time,
                    "sub_queries_count": len(sub_queries),
                    "total_retrieved_docs": result_data['total_retrieved_docs'],
                    "deduped_docs_count": len(deduped_sorted_docs)
                },
                processing_time=processing_time
            )

        except Exception as e:
            logger.exception(f"{self.agent_name} `_process_dimension_analysis` 出错")
            return AgentResponse(
                success=False,
                data={},
                error=f"{self.agent_name} 处理失败: {str(e)}",
                error_severity=ErrorSeverity.HIGH,
                metadata={"agent": self.agent_name},
                processing_time=time.time() - start_time
            )

    
    def _dedupe_and_sort_docs(self, sub_query_doc_info: List[Dict]) -> List[Dict]:
        all_docs = []
        for sq in sub_query_doc_info:
            all_docs.extend(sq.get("docs", []) or [])

        if not all_docs:
            return []

        # 去重（基于 doc["id"]）
        seen = set()
        unique_docs = []
        for doc in all_docs:
            doc_id = doc.get("id")
            if doc_id is None:
                continue
            if doc_id not in seen:
                seen.add(doc_id)
                # 确保 score 字段存在并为 float
                try:
                    doc_score = float(doc.get("score", 0.0))
                except Exception:
                    doc_score = 0.0
                unique_docs.append({
                    "id": doc_id,
                    "score": doc_score,
                    "text": doc.get("text", ""),
                    "source": doc.get("source", "unknown")
                })

        # 按 score 降序排序
        unique_docs.sort(key=lambda d: d.get("score", 0.0), reverse=True)
        return unique_docs

    
    def process(self, original_query: str, options: Dict[str, str]) -> AgentResponse:
        """处理查询（子类需要实现具体的提示词）"""
        raise NotImplementedError("子类必须实现 process 方法")