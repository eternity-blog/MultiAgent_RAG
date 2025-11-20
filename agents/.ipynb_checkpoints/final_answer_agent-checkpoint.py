# agents/final_answer_agent.py
import time
import re
import logging
from typing import Dict, Any

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse, ErrorSeverity
from core import BaseMedicalAgent, BaseLLMClient, AgentResponse, ErrorSeverity
from config import AGENT_CONFIG

logger = logging.getLogger("GenerateFinalAnswersAgent")


class GenerateFinalAnswersAgent:
    """最终答案生成代理 - 综合所有维度的思维链生成最终答案"""
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "GenerateFinalAnswersAgent"
    """
    def __init__(self, llm_client: BaseLLMClient):
        self.client = llm_client
        self.agent_name = "GenerateFinalAnswersAgent"
    
    def generate_final_answer(self, question: str, options: Dict[str, str], dimension_results: Dict) -> AgentResponse:
        """基于所有维度的思维链生成最终答案和最终推理链"""
        start_time = time.time()
        
        try:
            # 构建综合思维链摘要
            chain_summary = self._build_comprehensive_chain_summary(dimension_results)
            
            system_prompt = """You are a senior medical expert tasked with synthesizing multiple specialized analyses to answer multiple-choice questions.

CRITICAL REQUIREMENTS:
1. You MUST provide a clear final answer in the exact format: "FINAL ANSWER: [LETTER]" (e.g., "FINAL ANSWER: A")
2. You MUST provide a confidence score in the exact format: "CONFIDENCE: [0.0-1.0]"
3. You MUST provide comprehensive final reasoning in the exact format: "FINAL REASONING: [your detailed reasoning]"
4. Your reasoning MUST directly address the original question and synthesize insights from all specialized dimensions (disease, symptom, examination, treatment, ethics).
5. You MUST explicitly reference the original question context in your reasoning, including:
   - The specific roles and relationships described
   - The professional hierarchy and power dynamics
   - The core dilemma or decision point
   - What the question is actually testing

Your role is to integrate all available evidence and reasoning chains to identify the single best answer and provide a comprehensive final reasoning chain that directly addresses the original question context."""

            user_prompt = f"""
[ORIGINAL MULTIPLE-CHOICE QUESTION - THIS IS THE PRIMARY CONTEXT]
{question}

[AVAILABLE OPTIONS]
{chr(10).join([f"{key}. {value}" for key, value in options.items()])}

[COMPREHENSIVE DIMENSIONAL ANALYSES]
{chain_summary}

[CRITICAL INTEGRATION REQUIREMENTS]
You MUST synthesize insights from ALL dimensions while keeping the ORIGINAL QUESTION as your primary focus.

Pay SPECIAL ATTENTION to:
1. How does each dimension's analysis contribute to understanding the ORIGINAL QUESTION context?
2. Which dimensions provide the strongest evidence for specific options given the SPECIFIC SCENARIO?
3. Are there conflicting insights between dimensions that need resolution in the context of the original question?
4. What is the most clinically and ethically appropriate answer given ALL available evidence AND the specific context described?

[STRICT OUTPUT FORMAT REQUIREMENTS]
You MUST provide your response in the following exact format:

FINAL REASONING:
[Your comprehensive final reasoning here... 
- Start by re-stating and analyzing the original question context to ensure alignment
- Synthesize insights from all dimensions, highlighting the most relevant evidence FOR THIS SPECIFIC SCENARIO
- Explain why the correct answer best addresses the ORIGINAL QUESTION CONTEXT, including roles and relationships
- Explicitly address why other options are less appropriate GIVEN THE SPECIFIC CONTEXT
- Reference specific evidence from the specialized analyses that supports your conclusion IN THIS SCENARIO]

FINAL ANSWER: [Single uppercase letter only, e.g., A, B, C, etc.]
CONFIDENCE: [Number between 0.0 and 1.0]

Do not include any other text after the confidence score. Be precise and follow the format exactly."""

            response, api_metadata = self.client.chat_completion([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ], temperature=AGENT_CONFIG.FINAL_ANSWER_TEMP)
            
            # 解析最终答案和推理链
            final_answer_data = self._parse_final_answer_with_reasoning(response)
            
            processing_time = time.time() - start_time
            logger.info(f"最终答案生成完成，耗时 {processing_time:.2f}秒")
            
            return AgentResponse(
                success=True,
                data={
                    "final_reasoning": final_answer_data["reasoning"],
                    "final_answer": final_answer_data["answer"],
                    "final_confidence": final_answer_data["confidence"],
                    "raw_response": response
                },
                metadata={
                    "agent": self.agent_name,
                    "processing_time": processing_time,
                    "api_metadata": api_metadata
                },
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"最终答案生成失败: {str(e)}")
            return AgentResponse(
                success=False,
                data={},
                error=f"最终答案生成失败: {str(e)}",
                error_severity=ErrorSeverity.HIGH,
                metadata={"agent": self.agent_name},
                processing_time=time.time() - start_time
            )
    
    def _build_comprehensive_chain_summary(self, dimension_results: Dict) -> str:
        """构建所有维度思维链的综合摘要"""
        summary_parts = []
        
        for dimension, results in dimension_results.items():
            if not results:
                continue
                
            summary_parts.append(f"【{dimension.upper()} ANALYSIS】")
            
            # 使用第一个结果作为该维度的代表
            result = results[0]
            if result["result"]["success"]:
                agent_data = result["result"]
                
                # 添加思维链摘要
                chain_of_thought = agent_data.get("chain_of_thought", "")
                # 提取关键步骤进行摘要
                chain_summary = self._extract_key_chain_elements(chain_of_thought)
                summary_parts.append(f"Key Analysis: {chain_summary}")
                
                # 添加尝试性答案信息
                tentative_answer = agent_data.get("tentative_answer", "Unknown")
                answer_confidence = agent_data.get("answer_confidence", 0.5)
                answer_reasoning = agent_data.get("answer_reasoning", "")[:200] + "..." if len(agent_data.get("answer_reasoning", "")) > 200 else agent_data.get("answer_reasoning", "")
                
                summary_parts.append(f"Tentative Answer: {tentative_answer} (Dimension Confidence: {answer_confidence:.2f})")
                summary_parts.append(f"Key Reasoning: {answer_reasoning}")
                
                # 添加检索文档统计
                retrieved_docs_count = agent_data.get("retrieved_docs_count", 0)
                sub_queries_count = len(agent_data.get("sub_queries", []))
                summary_parts.append(f"Evidence Base: {retrieved_docs_count} documents from {sub_queries_count} sub-queries")
                
                summary_parts.append(f"Overall Dimension Confidence: {agent_data.get('confidence', 0.5):.2f}")
            else:
                summary_parts.append(f"Analysis Failed: {agent_data.get('error', 'Unknown error')}")
            
            summary_parts.append("")  # 空行分隔
        
        return "\n".join(summary_parts)
    
    def _extract_key_chain_elements(self, chain_of_thought: str) -> str:
        """从思维链中提取关键元素进行摘要"""
        key_elements = []
        
        # 查找结构化步骤
        steps = re.findall(r'STEP \d+: ([^\n]+)', chain_of_thought)
        if steps:
            key_elements.extend(steps[:3])  # 取前三个步骤
        
        # 如果没有找到结构化步骤，提取关键句子
        if not key_elements:
            sentences = re.split(r'[.!?]+', chain_of_thought)
            key_sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
            key_elements = key_sentences[:2]  # 取前两个关键句子
        
        return "; ".join(key_elements) if key_elements else chain_of_thought[:150] + "..."
    
    def _parse_final_answer_with_reasoning(self, response: str) -> Dict[str, Any]:
        """解析最终答案响应，包括最终推理链"""
        parsed = {
            "reasoning": response,
            "answer": None,
            "confidence": 0.5
        }
        
        # 提取最终推理链
        reasoning_patterns = [
            r'FINAL REASONING:\s*(.+?)(?=FINAL ANSWER:|CONFIDENCE:|$)',
            r'FINAL REASONING:\s*(.+)'
        ]
        
        for pattern in reasoning_patterns:
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                parsed["reasoning"] = match.group(1).strip()
                break
        
        # 提取最终答案
        answer_patterns = [
            r'FINAL ANSWER:\s*([A-Z])',
            r'FINAL ANSWER:\s*([A-Z])'
        ]
        
        for pattern in answer_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                parsed["answer"] = match.group(1).upper()
                break
        
        # 提取置信度
        confidence_patterns = [
            r'CONFIDENCE:\s*([0-9.]+)',
            r'Confidence:\s*([0-9.]+)'
        ]
        
        for pattern in confidence_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                try:
                    confidence = float(match.group(1))
                    if 0 <= confidence <= 1:
                        parsed["confidence"] = confidence
                    break
                except ValueError:
                    continue
        
        return parsed