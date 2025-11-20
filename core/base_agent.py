# core/base_agent.py
import time
import re
import logging
from typing import List, Dict, Optional, Any

# from .client import DeepSeekClient
from .local_client import BaseLLMClient
from .models import AgentResponse, ErrorSeverity
from config import SYSTEM_CONFIG
from rag_retriever import retrieve

logger = logging.getLogger("BaseMedicalAgent")


class BaseMedicalAgent:
    """基础医学代理类，提供通用功能"""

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
    
    
    def _process_dimension_analysis(self, original_query: str, sub_queries: List[str], system_prompt: str, user_prompt_template: str, temperature: float = 0.3, options: Dict[str, str] = None) -> AgentResponse:
        """处理维度分析：基于所有子查询的检索文档对原始问题生成统一的思维链和尝试性回答"""
        start_time = time.time()
        
        try:
            # 输入验证
            if not sub_queries or len(sub_queries) == 0:
                return AgentResponse(
                    success=False,
                    data={},
                    error="空子查询列表",
                    error_severity=ErrorSeverity.MEDIUM,
                    metadata={"agent": self.agent_name, "sub_queries": sub_queries}
                )
            
            # 为每个子查询单独检索文档
            all_retrieved_docs = []
            sub_query_doc_info = []
            
            for sub_query in sub_queries:
                try:
                    retrieved_docs = retrieve(sub_query, top_k=SYSTEM_CONFIG.MAX_RETRIEVAL)
                    
                    all_retrieved_docs.extend(retrieved_docs)
                    sub_query_doc_info.append({
                        "sub_query": sub_query,
                        "doc_count": len(retrieved_docs),
                        "docs": retrieved_docs
                    })
                    logger.info(f"{self.agent_name} 为子查询 '{sub_query[:50]}...' 检索到 {len(retrieved_docs)} 个文档")
                    
                except Exception as e:
                    logger.error(f"{self.agent_name} 子查询 '{sub_query}' 文档检索失败: {e}")
                    sub_query_doc_info.append({
                        "sub_query": sub_query,
                        "doc_count": 0,
                        "docs": [],
                        "error": str(e)
                    })
            
            # 构建统一的上下文文本
            context_text = self._build_unified_context_text(sub_query_doc_info)
            
            # 构建用户提示
            prompt_data = {
                "original_query": original_query,
                "sub_queries": "\n".join([f"- {query}" for query in sub_queries]),
                "retrieved_context": context_text,
                "options": "\n".join([f"{key}. {value}" for key, value in options.items()])
            }
            
            # 为统一的思维链分析增强用户提示模板
            user_prompt_template = self._enhance_prompt_for_unified_chain_of_thought(user_prompt_template)
            user_prompt = user_prompt_template.format(**prompt_data)
            
            response, api_metadata = self.client.chat_completion([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ], temperature=temperature)
            
            # 解析响应，提取统一的思维链和尝试性答案
            parsed_response = self._parse_unified_chain_of_thought_response(response)
            
            # 计算置信度
            confidence = self._calculate_confidence(parsed_response["chain_of_thought"], all_retrieved_docs)
            
            processing_time = time.time() - start_time
            logger.info(f"{self.agent_name} 处理 {len(sub_queries)} 个子查询完成，耗时 {processing_time:.2f}秒，置信度 {confidence:.2f}")
            
            # 构建结果数据
            response_data = {
                "original_query": original_query,
                "category": self.category,
                "sub_queries": sub_queries,
                "chain_of_thought": parsed_response["chain_of_thought"],
                "tentative_answer": parsed_response["tentative_answer"],
                "answer_confidence": parsed_response["answer_confidence"],
                "answer_reasoning": parsed_response["answer_reasoning"],
                # "category": self.category,
                "confidence": confidence,
                "retrieved_docs_count": len(all_retrieved_docs),
                "sub_query_doc_info": [
                    {
                        "sub_query": info["sub_query"],
                        "doc_count": info["doc_count"],
                        "docs": [
                            {
                                "id": doc["id"],
                                "score": round(doc["score"], 4),
                                "text": doc["text"][:200] + "..." if len(doc["text"]) > 200 else doc["text"],
                                "source": doc.get("source", "unknown")
                            }
                            for doc in info["docs"][:2]  # 每个子查询最多保留2个文档的简要信息
                        ]
                    }
                    for info in sub_query_doc_info
                ]
            }
            
            return AgentResponse(
                success=True,
                data=response_data,
                metadata={
                    "agent": self.agent_name,
                    "processing_time": processing_time,
                    "api_metadata": api_metadata,
                    "total_retrieved_docs": len(all_retrieved_docs),
                    "sub_queries_count": len(sub_queries)
                },
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"{self.agent_name} 处理过程中出现错误: {str(e)}")
            return AgentResponse(
                success=False,
                data={},
                error=f"{self.agent_name} 处理失败: {str(e)}",
                error_severity=ErrorSeverity.HIGH,
                metadata={"agent": self.agent_name, "sub_queries": sub_queries},
                processing_time=time.time() - start_time
            )
    
    def _build_unified_context_text(self, sub_query_doc_info: List[Dict]) -> str:
        """为所有子查询构建统一的上下文文本"""
        if not any(sq["doc_count"] > 0 for sq in sub_query_doc_info):
            return "No relevant medical literature was found for any sub-queries."
        
        context_lines = ["Relevant Medical Knowledge from All Sub-queries:"]
        
        # 合并所有文档，按相关性排序
        all_docs = []
        for sq_info in sub_query_doc_info:
            all_docs.extend(sq_info["docs"])
        
        # 按分数排序并去重（基于文档ID）
        seen_docs = set()
        unique_docs = []
        for doc in sorted(all_docs, key=lambda x: x['score'], reverse=True):
            if doc['id'] not in seen_docs:
                seen_docs.add(doc['id'])
                unique_docs.append(doc)
        
        # 使用前6个最相关的文档
        for i, doc in enumerate(unique_docs[:6], 1):
            text_preview = doc['text'][:350] + "..." if len(doc['text']) > 350 else doc['text']
            context_lines.append(f"[Document {i}, Score: {doc['score']:.3f}] {text_preview}")
        
        return "\n\n".join(context_lines)

    def _enhance_prompt_for_unified_chain_of_thought(self, user_prompt_template: str) -> str:
        """为统一的思维链分析增强用户提示模板"""
        chain_of_thought_section = """

[CRITICAL REQUIREMENTS - ORIGINAL QUESTION CONTEXT]
You MUST base your analysis PRIMARILY on the ORIGINAL QUESTION context and scenario. The retrieved documents provide background knowledge, but your reasoning MUST be grounded in the specific clinical scenario, relationships, and decision points described in the original question.

[THINKING PROCESS REQUIREMENTS - STRUCTURED APPROACH]
Based on ALL the retrieved medical documents from ALL sub-queries, provide a CLEAR and STRUCTURED analysis of the original multiple-choice question. Your thinking process MUST follow this structure:

STEP 1: ORIGINAL QUESTION CONTEXT ANALYSIS
- Identify the key clinical scenario, roles, and relationships in the original question
- Determine the specific decision points and ethical/professional dilemmas
- Analyze the power dynamics and professional hierarchy involved
- Clarify what the question is ACTUALLY asking about (not just the medical content)

STEP 2: EVIDENCE SYNTHESIS WITH QUESTION CONTEXT
- Extract and summarize the MOST RELEVANT evidence from retrieved documents
- Connect each piece of evidence to the SPECIFIC context of the original question
- Identify how the evidence supports or contradicts potential actions in this scenario
- Note conflicting or supporting evidence across documents

STEP 3: DIMENSIONAL ANALYSIS APPLIED TO ORIGINAL SCENARIO
- Apply your specialized domain knowledge to the SPECIFIC scenario in the question
- Consider how each piece of evidence relates to the actual decision the character must make
- Evaluate what actions are appropriate given the professional roles and relationships
- Identify the most clinically and ethically appropriate approach for THIS scenario

STEP 4: OPTION EVALUATION IN CONTEXT
- Systematically evaluate EACH available option against the original question context
- Consider which options respect the professional hierarchy while upholding ethical standards
- Identify which options are most appropriate for the specific role (e.g., resident vs. attending)
- Evaluate which options best address the core dilemma in the question

STEP 5: CONTEXTUAL REASONED CONCLUSION
- Synthesize all evidence and contextual factors to form a logical conclusion
- Explicitly state how the evidence supports the best answer for THIS specific scenario
- Explain why other options are less appropriate given the contextual constraints
- Acknowledge limitations and uncertainties specific to this scenario

[TENTATIVE ANSWER REQUIREMENTS]
After your comprehensive analysis, provide a single tentative answer that BEST FITS the original question context:

TENTATIVE ANSWER: [Option letter, e.g., A, B, C, or "Insufficient information"]
ANSWER CONFIDENCE: [0.0-1.0, based on how well the answer fits the original question context]
ANSWER REASONING: [Explicit reasoning linking evidence AND original question context to answer choice]

[FINAL OUTPUT FORMAT]
Structure your response EXACTLY as follows:

CHAIN OF THOUGHT:
STEP 1: ORIGINAL QUESTION CONTEXT ANALYSIS
[Your analysis here...]

STEP 2: EVIDENCE SYNTHESIS WITH QUESTION CONTEXT  
[Your synthesis here...]

STEP 3: DIMENSIONAL ANALYSIS APPLIED TO ORIGINAL SCENARIO
[Your dimensional analysis here...]

STEP 4: OPTION EVALUATION IN CONTEXT
[Your option evaluation here...]

STEP 5: CONTEXTUAL REASONED CONCLUSION
[Your conclusion here...]

TENTATIVE ANSWER: [Option]
ANSWER CONFIDENCE: [0.0-1.0]
ANSWER REASONING: [Your reasoning]
"""

        return user_prompt_template + chain_of_thought_section
    
    def _parse_unified_chain_of_thought_response(self, response: str) -> Dict[str, Any]:
        """解析代理响应，提取统一的思维链和尝试性答案"""
        parsed = {
            "chain_of_thought": response,
            "tentative_answer": None,
            "answer_confidence": 0.5,
            "answer_reasoning": ""
        }
        
        # 尝试提取思维链部分
        chain_sections = re.findall(r'CHAIN OF THOUGHT:\s*(.+?)(?=TENTATIVE ANSWER:|ANSWER CONFIDENCE:|ANSWER REASONING:|$)', 
                                   response, re.DOTALL | re.IGNORECASE)
        if chain_sections:
            parsed["chain_of_thought"] = chain_sections[0].strip()
        
        # 尝试提取尝试性答案
        answer_patterns = [
            r'TENTATIVE ANSWER:\s*([A-Z]|Insufficient information)',
            r'Tentative Answer:\s*([A-Z]|Insufficient information)',
            r'Recommended Answer:\s*([A-Z]|Insufficient information)'
        ]
        
        for pattern in answer_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                parsed["tentative_answer"] = match.group(1).upper() if match.group(1) != "Insufficient information" else "Unknown"
                break
        
        # 提取置信度
        confidence_patterns = [
            r'ANSWER CONFIDENCE:\s*([0-9.]+)',
            r'Answer Confidence:\s*([0-9.]+)',
            r'Confidence:\s*([0-9.]+)'
        ]
        
        for pattern in confidence_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                try:
                    confidence = float(match.group(1))
                    if 0 <= confidence <= 1:
                        parsed["answer_confidence"] = confidence
                    break
                except ValueError:
                    continue
        
        # 提取理由
        reasoning_patterns = [
            r'ANSWER REASONING:\s*(.+)',
            r'Answer Reasoning:\s*(.+)',
            r'Reasoning:\s*(.+)'
        ]
        
        for pattern in reasoning_patterns:
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                parsed["answer_reasoning"] = match.group(1).strip()
                break
        
        return parsed
    
    def _calculate_confidence(self, chain_of_thought: str, retrieved_docs: List[Dict[str, Any]]) -> float:
        """基于思维链内容和检索结果计算置信度"""
        base_confidence = 0.7  # 基础置信度
        
        # 1. 基于思维链结构质量和上下文结合的置信度
        structure_indicators = {
            "STEP 1: ORIGINAL QUESTION CONTEXT ANALYSIS": 0.9,
            "STEP 2: EVIDENCE SYNTHESIS WITH QUESTION CONTEXT": 0.9, 
            "STEP 3: DIMENSIONAL ANALYSIS APPLIED TO ORIGINAL SCENARIO": 0.9,
            "STEP 4: OPTION EVALUATION IN CONTEXT": 0.9,
            "STEP 5: CONTEXTUAL REASONED CONCLUSION": 0.9,
            "ORIGINAL QUESTION CONTEXT": 0.8,
            "SPECIFIC SCENARIO": 0.8,
            "PROFESSIONAL ROLES": 0.8,
            "POWER DYNAMICS": 0.8
        }
        
        # 检查思维链结构
        structure_count = sum(1 for indicator in structure_indicators if indicator in chain_of_thought)
        if structure_count >= 3:
            base_confidence += 0.15
        
        # 检查思维链长度和详细程度
        if len(chain_of_thought) > 400:
            base_confidence += 0.1
        
        # 检查上下文引用
        context_indicators = ["original question", "specific scenario", "context", "role", "relationship"]
        context_count = sum(1 for indicator in context_indicators if indicator in chain_of_thought.lower())
        if context_count >= 3:
            base_confidence += 0.1
        
        # 2. 基于检索文档质量的置信度调整
        if retrieved_docs:
            # 计算平均检索分数
            avg_score = sum(doc['score'] for doc in retrieved_docs) / len(retrieved_docs)
            # 高质量检索文档提高置信度
            if avg_score > 0.8:
                base_confidence += 0.1
            elif avg_score < 0.5:
                base_confidence -= 0.1
            
            # 检索文档数量影响
            if len(retrieved_docs) >= 6:
                base_confidence += 0.05
            elif len(retrieved_docs) <= 2:
                base_confidence -= 0.05
        
        return min(max(round(base_confidence, 2), 0.1), 1.0)  # 确保在0.1-1.0范围内
    
    def process(self, original_query: str, sub_queries: List[str], options: Dict[str, str]) -> AgentResponse:
        """处理查询（子类需要实现具体的提示词）"""
        raise NotImplementedError("子类必须实现 process 方法")