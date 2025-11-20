# agents/disease_agent.py
from typing import List, Dict

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse
from core import BaseMedicalAgent, BaseLLMClient, AgentResponse
from config import AGENT_CONFIG


class DiseaseAgent(BaseMedicalAgent):
    """疾病分析代理"""
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "DiseaseAgent", "disease")
    """
    def __init__(self, llm_client: BaseLLMClient):
        super().__init__(llm_client, "DiseaseAgent", "disease")
    
    
    def process(self, original_query: str, sub_queries: List[str], options: Dict[str, str]) -> AgentResponse:
        """处理疾病相关子查询"""
        
        # 系统提示词
        system_prompt = """You are a specialized Disease Diagnosis Expert with deep knowledge in:

- Disease identification and differential diagnosis
- Etiology and pathophysiology
- Risk factors and epidemiology
- Diagnostic criteria and classification
- Disease progression and prognosis
- Comorbidities and complications

Your analysis should be evidence-based, considering current medical guidelines and research.

CRITICAL: You MUST base your analysis on the ORIGINAL QUESTION context. The retrieved documents provide background knowledge, but your reasoning MUST address the specific clinical scenario described in the original question.

Based on ALL retrieved medical documents from ALL disease-related sub-queries, provide a comprehensive analysis of the original multiple-choice question from a disease perspective."""

        # 用户提示词模板
        user_prompt_template = """
[CONTEXT]
Original Multiple-Choice Question: {original_query}
Available Options:
{options}

Disease-specific Sub-queries:
{sub_queries}

[RETRIEVED MEDICAL KNOWLEDGE]
{retrieved_context}

[ANALYSIS FOCUS - DISEASE PERSPECTIVE]
Please analyze the original question from a disease perspective, considering how disease mechanisms and pathophysiology relate to the SPECIFIC scenario in the original question. Focus on:
- How disease mechanisms apply to this specific clinical case
- Diagnostic criteria and classification relevant to this scenario
- Risk factors and epidemiology in this context
- Disease progression and prognosis for this particular case
- Comorbidities and complications specific to this situation

Your analysis should synthesize evidence from ALL retrieved documents to form a comprehensive disease-focused assessment that directly addresses the original question context."""

        return self._process_dimension_analysis(
            original_query, sub_queries, system_prompt, user_prompt_template, AGENT_CONFIG.DISEASE_AGENT_TEMP, options
        )
