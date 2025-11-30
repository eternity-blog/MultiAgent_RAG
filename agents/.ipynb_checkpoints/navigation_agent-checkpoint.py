# agents/navigation_agent.py
import json
import time
import logging
from typing import Dict, List, Any

# from core import DeepSeekClient, AgentResponse, ErrorSeverity
from core import BaseLLMClient, AgentResponse, ErrorSeverity
from config import AGENT_CONFIG

logger = logging.getLogger("NavigationAgent")


class NavigationAgent:
    """基于Query动态选择相关维度"""

    """
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "NavigationAgent"
        self.temperature = AGENT_CONFIG.NAVIGATION_AGENT_TEMP
        self.available_dimensions = ["disease", "symptom", "examination", "treatment", "mechanism"]
        
        self.dimension_mapping = {
            '1': 'disease', '2': 'symptom', '3': 'examination', '4': 'treatment', '5': 'mechanism',
            'DISEASE': 'disease', 'SYMPTOM': 'symptom', 'EXAMINATION': 'examination', 'TREATMENT': 'treatment', 'MECHANISM': 'mechanism'
        }
    """
    
    def __init__(self, llm_client: BaseLLMClient):
        self.client = llm_client
        self.agent_name = "NavigationAgent"
        self.temperature = AGENT_CONFIG.NAVIGATION_AGENT_TEMP
        self.available_dimensions = ["disease", "symptom", "examination", "treatment", "mechanism"]
        
        self.dimension_mapping = {
            '1': 'disease', '2': 'symptom', '3': 'examination', '4': 'treatment', '5': 'mechanism',
            'DISEASE': 'disease', 'SYMPTOM': 'symptom', 'EXAMINATION': 'examination', 'TREATMENT': 'treatment', 'MECHANISM': 'mechanism'
        }

    
    def select_dimensions(self, query: str, options: Dict[str, str]) -> AgentResponse:
        start_time = time.time()
        
        try:
            system_prompt = """You are a medical query analysis specialist. Your task is to analyze medical multiple-choice questions and select the most relevant dimensions for comprehensive analysis.

AVAILABLE DIMENSIONS:
1. disease: Questions focused on diagnosis, disease identification, etiology, prognosis, or risk factors.
2. symptom: Questions focused on clinical manifestations, patient complaints, signs, and presentation features.
3. examination: Questions focused on diagnostic investigations including laboratory tests, imaging, pathology, physical examination findings, and diagnostic criteria.
4. treatment: Questions focused on therapeutic decisions, medications, procedures, surgeries, or clinical management steps.
5. mechanism: Questions focused on biological, pathological, physiological, or pharmacological mechanisms, including mechanism of action (MOA), pathophysiology, metabolic pathways, enzyme regulation, or causal explanations.

IMPORTANT:
- You MUST return dimension names in LOWERCASE only: "disease", "symptom", "examination", "treatment", "mechanism"
- Choose 1–4 dimensions that best match the primary logic needed to answer the question.
"""

            user_prompt = f"""
[ORIGINAL MULTIPLE-CHOICE QUESTION]
{query}

[AVAILABLE OPTIONS]
{chr(10).join([f"{key}. {value}" for key, value in options.items()])}

[ANALYSIS REQUIREMENTS]
Analyze the question and select the most relevant dimensions based on the core medical knowledge required to answer it. Consider:
- Whether the question focuses on identifying a disease
- Whether clinical symptoms or signs are central to the question
- Whether diagnostic tests, imaging, labs, pathology, or other examinations are involved
- Whether therapeutic decisions, medications, procedures, or management steps are relevant
- Whether the question is asking about underlying biological, physiological, pathological, or pharmacological mechanisms

[OUTPUT REQUIREMENTS]
Provide output in strict JSON format ONLY with selected dimensions:

{{
    "selected_dimensions": ["disease", "symptom", "examination"]
}}

CRITICAL RULES:
- Output only lowercase dimension names from: disease, symptom, examination, treatment, mechanism
- Select 1–4 dimensions
- Output ONLY the JSON object, with no additional text
"""

            response, api_metadata = self.client.chat_completion([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ], temperature=self.temperature)
            
            try:
                start_idx = response.find('{')
                end_idx = response.rfind('}') + 1
                if start_idx == -1 or end_idx == 0:
                    raise ValueError("响应中未找到JSON对象")
                    
                json_str = response[start_idx:end_idx]
                parsed_data = json.loads(json_str)
                
                if "selected_dimensions" not in parsed_data:
                    raise ValueError("缺少selected_dimensions字段")
                
                selected_dims = parsed_data["selected_dimensions"]
                normalized_dims = []
                
                for dim in selected_dims:
                    dim_str = str(dim).strip()
                    
                    if dim_str in self.dimension_mapping:
                        normalized_dims.append(self.dimension_mapping[dim_str])
                    else:
                        dim_lower = dim_str.lower()
                        if dim_lower in self.available_dimensions:
                            normalized_dims.append(dim_lower)
                        else:
                            logger.warning(f"无法识别的维度名称: {dim_str}")

                
                if not normalized_dims:
                    logger.warning("没有有效的维度选择，使用降级策略")
                    normalized_dims = ["disease"]  # 默认选择一个核心维度

                
                normalized_dims = list(dict.fromkeys(normalized_dims))[:4]  # 最多4个维度
                

                valid_dims = [dim for dim in normalized_dims if dim in self.available_dimensions]
                if len(valid_dims) < len(normalized_dims):
                    logger.warning(f"移除无效维度: {set(normalized_dims) - set(valid_dims)}")
                

                if len(valid_dims) < 1:
                    logger.warning("没有有效维度，添加默认维度")
                    valid_dims = ["disease"]  # 默认维度
                

                result_data = {
                    "selected_dimensions": valid_dims
                }
                
                processing_time = time.time() - start_time
                logger.info(f"维度选择完成: {result_data['selected_dimensions']}, 耗时 {processing_time:.2f}秒")
                
                return AgentResponse(
                    success=True,
                    data=result_data,
                    metadata={
                        "agent": self.agent_name,
                        "query": query,
                        "processing_time": processing_time,
                        "api_metadata": api_metadata
                    },
                    processing_time=processing_time
                )

            
            except (json.JSONDecodeError, ValueError) as e:
                logger.error(f"JSON解析失败: {str(e)}, 原始响应: {response[:200]}...")
                # 降级处理：选择所有维度
                fallback_data = {
                    "selected_dimensions": self.available_dimensions
                }
                
                return AgentResponse(
                    success=True,
                    data=fallback_data,
                    metadata={
                        "agent": self.agent_name,
                        "query": query,
                        "fallback_used": True,
                        "error": str(e),
                        "raw_response": response[:500]
                    },
                    processing_time=time.time() - start_time
                )

        
        except Exception as e:
            logger.error(f"维度选择过程中出现意外错误: {str(e)}")
            return AgentResponse(
                success=False,
                data={},
                error=f"维度选择失败: {str(e)}",
                error_severity=ErrorSeverity.MEDIUM,
                metadata={"agent": self.agent_name, "query": query},
                processing_time=time.time() - start_time
            )