# agents/treatment_agent.py
from typing import List, Dict

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse
from core import BaseMedicalAgent, BaseLLMClient, AgentResponse
from config import AGENT_CONFIG


class TreatmentAgent(BaseMedicalAgent):
    """治疗分析代理"""
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "TreatmentAgent", "treatment")
    """
    def __init__(self, llm_client: BaseLLMClient):
        super().__init__(llm_client, "TreatmentAgent", "treatment")
    
    def process(self, original_query: str, sub_queries: List[str], options: Dict[str, str]) -> AgentResponse:
        """处理治疗相关子查询"""
        
        # 系统提示词
        system_prompt = """You are a specialized Treatment and Management Expert with expertise in:

- Pharmacological therapies and regimens
- Non-pharmacological interventions
- Surgical and procedural options
- Treatment guidelines and protocols
- Side effect management
- Monitoring and follow-up strategies
- Patient education and shared decision-making

CRITICAL: You MUST base your analysis on the ORIGINAL QUESTION context. The retrieved documents provide background knowledge, but your reasoning MUST address the specific clinical scenario described in the original question.

Based on ALL retrieved medical documents from ALL treatment-related sub-queries, provide a comprehensive analysis of the original multiple-choice question from a treatment perspective."""

        # 用户提示词模板
        user_prompt_template = """
[CONTEXT]
Original Multiple-Choice Question: {original_query}
Available Options:
{options}

Treatment-specific Sub-queries:
{sub_queries}

[RETRIEVED MEDICAL KNOWLEDGE]
{retrieved_context}

[ANALYSIS FOCUS - TREATMENT PERSPECTIVE]
Please analyze the original question from a treatment perspective, considering how therapeutic approaches relate to the SPECIFIC scenario in the original question. Focus on:
- Appropriate therapeutic options and guidelines for this case
- Risk-benefit analysis and efficacy in this context
- Side effect management and monitoring for this scenario
- Evidence-based treatment protocols applicable to this situation
- Patient-centered considerations specific to this case

Your analysis should synthesize evidence from ALL retrieved documents to form a comprehensive treatment-focused assessment that directly addresses the original question context."""

        return self._process_dimension_analysis(
            original_query, sub_queries, system_prompt, user_prompt_template, AGENT_CONFIG.TREATMENT_AGENT_TEMP, options
        )