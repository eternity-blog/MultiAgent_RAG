# agents/query_split_agent.py
import json
import time
import logging
from typing import Dict, List, Any

# from core import DeepSeekClient, AgentResponse, ErrorSeverity
from core import BaseLLMClient, AgentResponse, ErrorSeverity

logger = logging.getLogger("QuerySplitAgent")


class QuerySplitAgent:
    """查询分解代理 - 将医学查询分解为多个维度"""
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "QuerySplitAgent"
    """
    def __init__(self, llm_client: BaseLLMClient):
        self.client = llm_client
        self.agent_name = "QuerySplitAgent"
    
    def split_query(self, query: str) -> AgentResponse:
        """分解医学查询为多个维度"""
        start_time = time.time()
        
        try:
            # 输入验证
            if not query or len(query.strip()) == 0:
                return AgentResponse(
                    success=False,
                    data={},
                    error="空查询输入",
                    error_severity=ErrorSeverity.HIGH,
                    metadata={"agent": self.agent_name, "query": query}
                )
            
            # 系统提示词
            system_prompt = """You are a medical query analysis specialist. Your task is to decompose complex medical queries into five key dimensions:

1. DISEASE: Related to disease diagnosis, etiology, pathophysiology, prognosis
2. SYMPTOM: Related to clinical manifestations, symptoms, signs, presentation
3. EXAMINATION: Related to diagnostic methods, lab tests, imaging studies, procedures  
4. TREATMENT: Related to therapeutic approaches, medications, surgeries, management
5. ETHICS: Related to medical ethics principles, patient rights, doctor-patient communication, privacy protection, end-of-life care, informed consent

Generate 2-3 specific sub-queries for each dimension to ensure comprehensive coverage of the original query."""

            # 用户提示词
            user_prompt = f"""
Analyze the following medical query and decompose it into five dimensions:

[ORIGINAL QUERY]
{query}

[OUTPUT REQUIREMENTS]
Provide output in strict JSON format only:

{{
    "original_query": "{query}",
    "sub_queries": {{
        "disease": ["sub-query 1", "sub-query 2", "sub-query 3"],
        "symptom": ["sub-query 1", "sub-query 2"],
        "examination": ["sub-query 1", "sub-query 2", "sub-query 3"],
        "treatment": ["sub-query 1", "sub-query 2"],
        "ethics": ["sub-query 1", "sub-query 2"]
    }},
    "confidence_scores": {{
        "disease": 0.0,  // Please provide an appropriate confidence score based on disease relevance
        "symptom": 0.0,  // Please provide an appropriate confidence score based on symptom relevance
        "examination": 0.0,  // Please provide an appropriate confidence score based on examination relevance
        "treatment": 0.0,  // Please provide an appropriate confidence score based on treatment relevance
        "ethics": 0.0  // Please provide an appropriate confidence score based on ethics relevance
    }}
}}

Ensure each dimension has 2-3 specific, actionable sub-queries.
Provide appropriate confidence scores (0.0-1.0) for each dimension based on how relevant and well-supported they are for the original query."""

            response, api_metadata = self.client.chat_completion([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ], temperature=0.1)
            
            # 解析JSON响应
            try:
                start_idx = response.find('{')
                end_idx = response.rfind('}') + 1
                if start_idx == -1 or end_idx == 0:
                    raise ValueError("响应中未找到JSON对象")
                    
                json_str = response[start_idx:end_idx]
                parsed_data = json.loads(json_str)
                
                # 验证必需字段
                required_fields = ["original_query", "sub_queries", "confidence_scores"]
                for field in required_fields:
                    if field not in parsed_data:
                        raise ValueError(f"缺少必需字段: {field}")
                
                # 验证置信度分数范围
                confidence_scores = parsed_data["confidence_scores"]
                for dimension, score in confidence_scores.items():
                    if not isinstance(score, (int, float)) or score < 0 or score > 1:
                        logger.warning(f"维度 {dimension} 的置信度分数 {score} 不在有效范围内 (0-1)")
                        # 自动修正超出范围的置信度分数
                        confidence_scores[dimension] = max(0.0, min(1.0, float(score)))
                
                processing_time = time.time() - start_time
                logger.info(f"查询分解成功完成，耗时 {processing_time:.2f}秒")
                
                return AgentResponse(
                    success=True,
                    data=parsed_data,
                    metadata={
                        "agent": self.agent_name,
                        "query": query,
                        "processing_time": processing_time,
                        "api_metadata": api_metadata
                    },
                    processing_time=processing_time
                )
                
            except (json.JSONDecodeError, ValueError) as e:
                logger.error(f"JSON解析失败: {str(e)}")
                return AgentResponse(
                    success=False,
                    data={},
                    error=f"JSON解析失败: {str(e)}",
                    error_severity=ErrorSeverity.MEDIUM,
                    metadata={
                        "agent": self.agent_name,
                        "query": query,
                        "raw_response": response[:500],
                        "api_metadata": api_metadata
                    },
                    processing_time=time.time() - start_time
                )
            
        except Exception as e:
            logger.error(f"查询分解过程中出现意外错误: {str(e)}")
            return AgentResponse(
                success=False,
                data={},
                error=f"意外错误: {str(e)}",
                error_severity=ErrorSeverity.CRITICAL,
                metadata={"agent": self.agent_name, "query": query},
                processing_time=time.time() - start_time
            )