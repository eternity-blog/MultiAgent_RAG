# agents/symptom_agent.py
from typing import List, Dict

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse
from core import BaseMedicalAgent, BaseLLMClient, AgentResponse
from config import AGENT_CONFIG


class SymptomAgent(BaseMedicalAgent):
    """症状分析代理"""
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "SymptomAgent", "symptom")
    """
    def __init__(self, llm_client: BaseLLMClient):
        super().__init__(llm_client, "SymptomAgent", "symptom")
    
    def process(self, original_query: str, sub_queries: List[str], options: Dict[str, str]) -> AgentResponse:
        """处理症状相关子查询"""
        
        # 系统提示词
        system_prompt = """You are a specialized Symptom Analysis Expert with expertise in:

- Symptom characterization and quantification
- Symptom patterns and temporal relationships
- Red flag identification
- Symptom clusters and syndromes
- Quality of life impact assessment
- Palliative and supportive approaches

CRITICAL: You MUST base your analysis on the ORIGINAL QUESTION context. The retrieved documents provide background knowledge, but your reasoning MUST address the specific clinical scenario described in the original question.

Based on ALL retrieved medical documents from ALL symptom-related sub-queries, provide a comprehensive analysis of the original multiple-choice question from a symptom perspective."""

        # 用户提示词模板
        user_prompt_template = """
[CONTEXT]
Original Multiple-Choice Question: {original_query}
Available Options:
{options}

Symptom-specific Sub-queries:
{sub_queries}

[RETRIEVED MEDICAL KNOWLEDGE]
{retrieved_context}

[ANALYSIS FOCUS - SYMPTOM PERSPECTIVE]
Please analyze the original question from a symptom perspective, considering how symptom patterns and clinical manifestations relate to the SPECIFIC scenario in the original question. Focus on:
- Symptom characterization and patterns in this specific case
- Clinical significance and red flags for this patient scenario
- Symptom clusters and syndromes relevant to this context
- Temporal relationships and progression in this situation
- Impact on diagnosis and management for this particular case

Your analysis should synthesize evidence from ALL retrieved documents to form a comprehensive symptom-focused assessment that directly addresses the original question context."""

        return self._process_dimension_analysis(
            original_query, sub_queries, system_prompt, user_prompt_template, AGENT_CONFIG.SYMPTOM_AGENT_TEMP, options
        )
