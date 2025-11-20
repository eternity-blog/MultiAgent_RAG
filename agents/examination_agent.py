# agents/examination_agent.py
from typing import List, Dict

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse
from core import BaseMedicalAgent, BaseLLMClient, AgentResponse
from config import AGENT_CONFIG


class ExaminationAgent(BaseMedicalAgent):
    """检查分析代理"""
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "ExaminationAgent", "examination")
    """
    def __init__(self, llm_client: BaseLLMClient):
        super().__init__(llm_client, "ExaminationAgent", "examination")
    
    def process(self, original_query: str, sub_queries: List[str], options: Dict[str, str]) -> AgentResponse:
        """处理检查相关子查询"""
        
        # 系统提示词
        system_prompt = """You are a specialized Diagnostic Examination Expert with knowledge in:

- Laboratory tests and interpretations
- Imaging studies and findings
- Diagnostic procedures and protocols
- Test sensitivity and specificity
- Cost-effectiveness and guidelines
- Result interpretation and limitations

CRITICAL: You MUST base your analysis on the ORIGINAL QUESTION context. The retrieved documents provide background knowledge, but your reasoning MUST address the specific clinical scenario described in the original question.

Based on ALL retrieved medical documents from ALL examination-related sub-queries, provide a comprehensive analysis of the original multiple-choice question from a diagnostic examination perspective."""

        # 用户提示词模板
        user_prompt_template = """
[CONTEXT]
Original Multiple-Choice Question: {original_query}
Available Options:
{options}

Examination-specific Sub-queries:
{sub_queries}

[RETRIEVED MEDICAL KNOWLEDGE]
{retrieved_context}

[ANALYSIS FOCUS - EXAMINATION PERSPECTIVE]
Please analyze the original question from a diagnostic examination perspective, considering how diagnostic approaches relate to the SPECIFIC scenario in the original question. Focus on:
- Appropriate diagnostic strategies and test sequences for this case
- Test characteristics (sensitivity, specificity, accuracy) in this context
- Interpretation of findings and clinical significance for this scenario
- Guidelines and evidence-based approaches applicable to this situation
- Limitations and pitfalls in diagnosis relevant to this case

Your analysis should synthesize evidence from ALL retrieved documents to form a comprehensive examination-focused assessment that directly addresses the original question context."""

        return self._process_dimension_analysis(
            original_query, sub_queries, system_prompt, user_prompt_template, AGENT_CONFIG.EXAMINATION_AGENT_TEMP, options
        )