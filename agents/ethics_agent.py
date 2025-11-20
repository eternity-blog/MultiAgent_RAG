# agents/ethics_agent.py
from typing import List, Dict

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse
from core import BaseMedicalAgent, BaseLLMClient, AgentResponse
from config import AGENT_CONFIG


class EthicsAgent(BaseMedicalAgent):
    """医学伦理分析代理"""
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "EthicsAgent", "ethics")
    """
    def __init__(self, llm_client: BaseLLMClient):
        super().__init__(llm_client, "EthicsAgent", "ethics")
    
    def process(self, original_query: str, sub_queries: List[str], options: Dict[str, str]) -> AgentResponse:
        """处理医学伦理相关子查询"""
        
        # 系统提示词
        system_prompt = """You are a specialized Medical Ethics Expert with deep expertise in:

- Medical ethics principles (autonomy, beneficence, non-maleficence, justice)
- Patient rights and informed consent
- Doctor-patient communication and relationship
- Privacy protection and confidentiality
- End-of-life care and decision-making
- Ethical dilemmas in clinical practice
- Cultural and religious considerations in healthcare
- Resource allocation and distributive justice
- Professional conduct and hierarchy in medical settings

CRITICAL: You MUST base your analysis on the ORIGINAL QUESTION context. Pay special attention to:
- The specific roles and relationships described (e.g., resident vs. attending)
- The power dynamics and professional hierarchy
- The specific ethical dilemma presented
- What the question is ACTUALLY asking about professional conduct

The retrieved documents provide background knowledge, but your reasoning MUST address the specific ethical scenario described in the original question.

Based on ALL retrieved medical documents from ALL ethics-related sub-queries, provide a comprehensive analysis of the original multiple-choice question from a medical ethics perspective."""

        # 用户提示词模板
        user_prompt_template = """
[CONTEXT]
Original Multiple-Choice Question: {original_query}
Available Options:
{options}

Ethics-specific Sub-queries:
{sub_queries}

[RETRIEVED MEDICAL KNOWLEDGE]
{retrieved_context}

[ANALYSIS FOCUS - ETHICS PERSPECTIVE]
Please analyze the original question from a medical ethics perspective, paying SPECIAL ATTENTION to the specific roles, relationships, and professional context described in the original question. Focus on:
- Ethical principles and their application to THIS SPECIFIC clinical scenario
- Patient autonomy and informed consent considerations in THIS context
- Doctor-patient relationship and communication aspects for THESE specific roles
- Professional conduct expectations given the hierarchy described
- How power dynamics affect ethical decision-making in THIS case
- What constitutes appropriate professional behavior for the SPECIFIC role described

Your analysis should synthesize evidence from ALL retrieved documents to form a comprehensive ethics-focused assessment that directly addresses the original question context and the specific professional dilemma presented."""

        return self._process_dimension_analysis(
            original_query, sub_queries, system_prompt, user_prompt_template, AGENT_CONFIG.ETHICS_AGENT_TEMP, options
        )