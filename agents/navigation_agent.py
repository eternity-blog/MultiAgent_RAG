# agents/navigation_agent.py
import json
import time
import logging
from typing import Dict, List, Any

# from core import DeepSeekClient, AgentResponse, ErrorSeverity
from core import LocalModelClient, AgentResponse, ErrorSeverity
from config import AGENT_CONFIG


logger = logging.getLogger("NavigationAgent")


class NavigationAgent:
    
    def __init__(self, llm_client: LocalModelClient):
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
            system_prompt = """You are a medical reasoning router. Your task is to analyze a medical question and route it to the most relevant knowledge dimensions.

### 1. ALLOWED OUTPUT KEYS (SELECT FROM THIS LIST ONLY)
You must map the question's intent to one of these 5 specific keys. Do NOT create new keys.

1. "disease"
   - Select this for: Questions focused on diagnosis, disease identification, etiology, prognosis, or risk factors.
2. "symptom"
   - Select this for: Questions focused on clinical manifestations, patient complaints, signs, and presentation features.
3. "examination"
   - Select this for: Questions focused on diagnostic investigations including laboratory tests, imaging, pathology, physical examination findings, and diagnostic criteria.
4. "treatment"
   - Select this for: Questions focused on therapeutic decisions, medications, procedures, surgeries, or clinical management steps.
5. "mechanism"
   - Select this for: Questions focused on biological, pathological, physiological, or pharmacological mechanisms, including mechanism of action (MOA), pathophysiology, metabolic pathways, enzyme regulation, or causal explanations.

### 2. STRICT CONSTRAINTS
- The JSON field "selected_dimensions" must ONLY contain strings from the list above: ["disease", "symptom", "examination", "treatment", "mechanism"].
- **NEVER** output sub-categories like "risk factors", "diagnosis", or "drugs" as keys. Map them to their parent dimension.
- Example: If the question asks about "risk factors", you MUST output "disease".
"""

            user_prompt = f"""
### INPUT
Question: {query}
Options:
{chr(10).join([f"- {value}" for key, value in options.items()])}

### INSTRUCTIONS
1. Analyze the medical intent.
2. Select 1 to 3 dimensions from the ALLOWED keys.
3. Output VALID JSON.

### OUTPUT FORMAT
{{
    "reasoning": "Brief explanation mapping the question intent to the dimension.",
    "selected_dimensions": ["treatment", "disease"]
}}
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

                
                normalized_dims = list(dict.fromkeys(normalized_dims))[:3]
                

                valid_dims = [dim for dim in normalized_dims if dim in self.available_dimensions]
                if len(valid_dims) < len(normalized_dims):
                    logger.warning(f"移除无效维度: {set(normalized_dims) - set(valid_dims)}")
                

                if len(valid_dims) < 1:
                    logger.warning("没有有效维度，添加默认维度")
                    valid_dims = ["disease"]
                

                result_data = {
                    "selected_dimensions": valid_dims,
                    "reasoning": parsed_data.get("reasoning", "No reasoning provided") # 保存推理过程供调试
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
                        "api_metadata": api_metadata,
                        "reasoning_trace": result_data["reasoning"]
                    },
                    processing_time=processing_time
                )

            
            except (json.JSONDecodeError, ValueError) as e:
                logger.error(f"JSON解析失败: {str(e)}, 原始响应: {response[:200]}...")

                fallback_data = {
                    "selected_dimensions": self.available_dimensions 
                }
                
                return AgentResponse(
                    success=True, # 标记为 True 以允许流程继续，但在 metadata 中记录 fallback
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
