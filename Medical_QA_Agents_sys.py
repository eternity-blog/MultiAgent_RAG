# -*- coding: utf-8 -*-
"""
Medical_QA_Agents_sys.py - 医学QA多智能体系统
"""

import os
import json
import logging
import time
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import re
import backoff
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed

# 导入OpenAI SDK
from openai import OpenAI

# 导入RAG检索器
from rag_retriever import retrieve, make_rag_prompt, health_info

# 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key-here")
DEEPSEEK_API_URL = "https://api.deepseek.com"
MAX_RETRIEVAL = 3

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(asctime)s - %(name)s - %(message)s'
)
logger = logging.getLogger("Medical_QA_Agents_sys")


class ErrorSeverity(Enum):
    """错误严重性级别"""
    LOW = "low"
    MEDIUM = "medium" 
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class AgentResponse:
    """标准化的代理响应格式"""
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None
    error_severity: Optional[ErrorSeverity] = None
    metadata: Optional[Dict[str, Any]] = None
    processing_time: Optional[float] = None


class DeepSeekClient:
    """使用OpenAI SDK处理与DeepSeek API的所有通信"""
    
    def __init__(self, api_key: str, base_url: str):
        # 验证API密钥
        self._validate_api_key(api_key)
        
        # 初始化OpenAI客户端
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        logger.info(f"初始化DeepSeek客户端，使用base_url: {base_url}")
    
    def _validate_api_key(self, api_key: str):
        """验证API密钥格式"""
        if not api_key or api_key == "your-deepseek-api-key-here":
            raise ValueError("API密钥未设置或仍为默认值，请设置DEEPSEEK_API_KEY环境变量")
    
    @backoff.on_exception(
        backoff.expo,
        (Exception,),
        max_tries=3,
        max_time=30
    )
    def chat_completion(self, messages: List[Dict], temperature: float = 0.3, max_tokens: int = 2048) -> Tuple[str, Dict[str, Any]]:
        """使用OpenAI SDK的聊天补全接口，带有重试机制"""
        try:
            logger.info(f"发送请求到DeepSeek API，消息数量: {len(messages)}")
            
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False
            )
            
            # 从响应中提取内容
            content = response.choices[0].message.content
            logger.info(f"API调用成功，响应长度: {len(content)} 字符")
            
            # 返回响应和元数据
            metadata = {
                "model": getattr(response, 'model', 'unknown'),
                "usage": getattr(response, 'usage', {}),
                "created": getattr(response, 'created', None)
            }
            
            return content, metadata
            
        except Exception as e:
            logger.error(f"DeepSeek API调用失败: {e}")
            
            # 提供更具体的错误信息
            if "401" in str(e):
                raise Exception("API认证失败 (401)。请检查: 1) API密钥是否正确 2) API密钥是否过期 3) 账户是否有足够余额")
            elif "429" in str(e):
                raise Exception("API调用频率超限 (429)，请稍后重试")
            elif "timeout" in str(e).lower():
                raise Exception("API请求超时，请检查网络连接")
            else:
                raise


class BaseMedicalAgent:
    """基础医学代理类，提供通用功能"""
    
    def __init__(self, deepseek_client: DeepSeekClient, agent_name: str, category: str):
        self.client = deepseek_client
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
                    retrieved_docs = retrieve(sub_query, top_k=MAX_RETRIEVAL)
                    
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
                "sub_queries": sub_queries,
                "chain_of_thought": parsed_response["chain_of_thought"],
                "tentative_answer": parsed_response["tentative_answer"],
                "answer_confidence": parsed_response["answer_confidence"],
                "answer_reasoning": parsed_response["answer_reasoning"],
                "category": self.category,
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


class QuerySplitAgent:
    """查询分解代理 - 将医学查询分解为多个维度"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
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


class DiseaseAgent(BaseMedicalAgent):
    """疾病分析代理"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "DiseaseAgent", "disease")
    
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
            original_query, sub_queries, system_prompt, user_prompt_template, 0.2, options
        )


class SymptomAgent(BaseMedicalAgent):
    """症状分析代理"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "SymptomAgent", "symptom")
    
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
            original_query, sub_queries, system_prompt, user_prompt_template, 0.3, options
        )


class ExaminationAgent(BaseMedicalAgent):
    """检查分析代理"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "ExaminationAgent", "examination")
    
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
            original_query, sub_queries, system_prompt, user_prompt_template, 0.25, options
        )


class TreatmentAgent(BaseMedicalAgent):
    """治疗分析代理"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "TreatmentAgent", "treatment")
    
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
            original_query, sub_queries, system_prompt, user_prompt_template, 0.2, options
        )


class EthicsAgent(BaseMedicalAgent):
    """医学伦理分析代理"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        super().__init__(deepseek_client, "EthicsAgent", "ethics")
    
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
            original_query, sub_queries, system_prompt, user_prompt_template, 0.25, options
        )


class GenerateFinalAnswersAgent:
    """最终答案生成代理 - 综合所有维度的思维链生成最终答案"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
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
            ], temperature=0.1)
            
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


class MedicalQACoordinator:
    """医学QA协调器 - 主协调系统 - 支持维度并行处理"""
    
    def __init__(self, api_key: str, max_workers: int = 5):
        self.deepseek_client = DeepSeekClient(api_key, DEEPSEEK_API_URL)
        self.max_workers = max_workers  # 并行工作线程数
        
        # 初始化所有代理
        self.query_split_agent = QuerySplitAgent(self.deepseek_client)
        self.disease_agent = DiseaseAgent(self.deepseek_client)
        self.symptom_agent = SymptomAgent(self.deepseek_client)
        self.examination_agent = ExaminationAgent(self.deepseek_client)
        self.treatment_agent = TreatmentAgent(self.deepseek_client)
        self.ethics_agent = EthicsAgent(self.deepseek_client)
        self.final_answer_agent = GenerateFinalAnswersAgent(self.deepseek_client)
        
        self.agent_mapping = {
            "disease": self.disease_agent,
            "symptom": self.symptom_agent,
            "examination": self.examination_agent,
            "treatment": self.treatment_agent,
            "ethics": self.ethics_agent
        }
        
        # 检查RAG系统状态
        self._check_rag_system()
    
    def _check_rag_system(self):
        """检查RAG系统状态"""
        try:
            rag_status = health_info()
            logger.info(f"RAG系统状态: {rag_status}")
            
            if not rag_status.get("embeddings_loaded", False):
                logger.warning("RAG系统嵌入向量未加载，将在首次检索时自动加载")
            
            # 测试检索功能
            test_results = retrieve("test", top_k=1)
            logger.info(f"RAG检索测试成功，检索到 {len(test_results)} 个文档")
            
        except Exception as e:
            logger.error(f"RAG系统检查失败: {e}")
    
    def _process_dimension_parallel(self, dimension: str, question: str, sub_queries: List[str], options: Dict[str, str]) -> Dict[str, Any]:
        """并行处理单个维度"""
        try:
            logger.info(f"   并行处理 {dimension} 维度 ({len(sub_queries)} 个子查询)...")
            
            agent = self.agent_mapping.get(dimension)
            if not agent:
                logger.warning(f"   ⚠️ 未找到 {dimension} 维度的代理")
                return {
                    "dimension": dimension,
                    "success": False,
                    "error": f"未找到 {dimension} 维度的代理"
                }
            
            # 处理该维度的所有子查询，生成统一的思维链
            result = agent.process(question, sub_queries, options)
            
            return {
                "dimension": dimension,
                "sub_queries": sub_queries,
                "result": {
                    "success": result.success,
                    "chain_of_thought": result.data.get("chain_of_thought", "") if result.success else "",
                    "tentative_answer": result.data.get("tentative_answer") if result.success else None,
                    "answer_confidence": result.data.get("answer_confidence", 0) if result.success else 0,
                    "answer_reasoning": result.data.get("answer_reasoning", "") if result.success else "",
                    "confidence": result.data.get("confidence", 0) if result.success else 0,
                    "error": result.error if not result.success else None,
                    "retrieved_docs_count": result.data.get("retrieved_docs_count", 0) if result.success else 0,
                    "sub_query_doc_info": result.data.get("sub_query_doc_info", []) if result.success else []
                }
            }
            
        except Exception as e:
            logger.error(f"维度 {dimension} 处理异常: {str(e)}")
            return {
                "dimension": dimension,
                "success": False,
                "error": str(e)
            }
    
    def process_medical_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理医学选择题 - 支持维度并行处理
        
        参数:
            question_data: 包含问题数据的字典，格式为:
                {
                    "question": "问题文本",
                    "options": {"A": "选项A", "B": "选项B", ...},
                    "answer": "正确答案文本",
                    "answer_idx": "正确答案索引",
                    "meta_info": "元信息"
                }
            
        返回:
            包含处理结果的字典
        """
        start_time = time.time()
        
        try:
            question = question_data["question"]
            options = question_data["options"]
            
            logger.info(f"🔍 开始处理选择题: {question[:100]}...")
            logger.info(f"📝 选项数量: {len(options)}")
            
            # 第一步: 查询分解
            logger.info("📊 第一步: 查询分解...")
            split_result = self.query_split_agent.split_query(question)
            
            if not split_result.success:
                return {
                    "success": False,
                    "error": split_result.error,
                    "error_severity": split_result.error_severity.value if split_result.error_severity else "unknown",
                    "question_data": question_data,
                    "processing_time": round(time.time() - start_time, 2)
                }
            
            split_data = split_result.data
            logger.info("✅ 查询分解完成")
            
            # 第二步: 并行处理子查询（所有维度并行处理）
            logger.info("🔄 第二步: 并行处理子查询...")
            dimension_results = {}
            
            # 使用线程池并行处理所有维度
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # 提交所有维度处理任务
                future_to_dimension = {}
                for dimension, sub_queries in split_data["sub_queries"].items():
                    future = executor.submit(
                        self._process_dimension_parallel,
                        dimension, question, sub_queries, options
                    )
                    future_to_dimension[future] = dimension
                
                # 收集所有结果
                for future in as_completed(future_to_dimension):
                    dimension = future_to_dimension[future]
                    try:
                        result = future.result()
                        dimension_results[dimension] = [result]
                        logger.info(f"   ✅ {dimension} 维度处理完成")
                    except Exception as e:
                        logger.error(f"   ❌ {dimension} 维度处理失败: {e}")
                        dimension_results[dimension] = [{
                            "dimension": dimension,
                            "success": False,
                            "error": str(e)
                        }]
            
            # 第三步: 生成最终答案和最终推理链
            logger.info("🎯 第三步: 生成最终答案和推理链...")
            final_answer_result = self.final_answer_agent.generate_final_answer(
                question, options, dimension_results
            )
            
            # 计算总体统计
            summary = self._generate_summary(dimension_results)
            
            # 构建最终结果
            result = {
                "success": True,
                "question_data": question_data,
                "query_analysis": split_data,
                "dimension_results": dimension_results,
                "final_answer": final_answer_result.data if final_answer_result.success else {},
                "summary": summary,
                "answer_aggregation": self._aggregate_tentative_answers(dimension_results),
                "processing_time": round(time.time() - start_time, 2)
            }
            
            # 如果最终答案生成成功，添加预测信息
            if final_answer_result.success:
                predicted_answer = final_answer_result.data.get("final_answer")
                correct_answer = question_data.get("answer_idx", "")
                result["predicted_answer"] = predicted_answer
                result["correct_answer"] = correct_answer
                result["is_correct"] = (predicted_answer == correct_answer)
            
            # 记录并行处理性能
            parallel_time = time.time() - start_time
            logger.info(f"✅ 问题处理完成，总耗时: {result['processing_time']}秒")
            
            # 估算串行处理时间（用于对比）
            # estimated_serial_time = parallel_time * 1.8  # 估算值
            # speedup = estimated_serial_time / parallel_time if parallel_time > 0 else 1
            # logger.info(f"🚀 并行加速比: {speedup:.2f}x (估算)")
            
            return result
            
        except Exception as e:
            logger.error(f"处理医学问题时出现系统错误: {e}")
            return {
                "success": False,
                "error": f"系统错误: {str(e)}",
                "error_severity": "critical",
                "question_data": question_data,
                "processing_time": round(time.time() - start_time, 2)
            }
    
    def _generate_summary(self, dimension_results: Dict) -> Dict[str, Any]:
        """生成处理摘要"""
        total_dimensions = len(dimension_results)
        successful_dimensions = 0
        confidence_scores = []
        total_retrieved_docs = 0
        total_sub_queries = 0
        
        # 尝试性答案统计
        tentative_answer_votes = {}
        tentative_answer_confidences = {}
        
        for dimension, results in dimension_results.items():
            if results and results[0].get("success", False) and results[0]["result"]["success"]:
                successful_dimensions += 1
                result_data = results[0]["result"]
                
                confidence = result_data.get("confidence", 0.5)
                confidence_scores.append(confidence)
                
                # 统计检索文档和子查询
                total_retrieved_docs += result_data.get("retrieved_docs_count", 0)
                total_sub_queries += len(results[0].get("sub_queries", []))
                
                # 统计尝试性答案
                tentative_answer = result_data.get("tentative_answer")
                if tentative_answer and tentative_answer != "Unknown":
                    answer_conf = result_data.get("answer_confidence", 0.5)
                    
                    if tentative_answer not in tentative_answer_votes:
                        tentative_answer_votes[tentative_answer] = 0
                        tentative_answer_confidences[tentative_answer] = []
                    
                    tentative_answer_votes[tentative_answer] += 1
                    tentative_answer_confidences[tentative_answer].append(answer_conf)
        
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        
        summary = {
            "total_dimensions": total_dimensions,
            "successful_dimensions": successful_dimensions,
            "success_rate": successful_dimensions / total_dimensions if total_dimensions > 0 else 0,
            "total_sub_queries": total_sub_queries,
            "total_retrieved_docs": total_retrieved_docs,
            "average_confidence": round(avg_confidence, 3),
            "dimensions_covered": list(dimension_results.keys()),
            "parallel_workers": self.max_workers
        }
        
        # 添加尝试性答案统计
        if tentative_answer_votes:
            summary["tentative_answer_distribution"] = tentative_answer_votes
            summary["average_tentative_confidence"] = {
                answer: round(sum(confs) / len(confs), 3)
                for answer, confs in tentative_answer_confidences.items()
            }
        
        return summary
    
    def _aggregate_tentative_answers(self, dimension_results: Dict) -> Dict[str, Any]:
        """聚合各维度的尝试性答案"""
        answer_votes = {}
        answer_reasoning = {}
        
        for dimension, results in dimension_results.items():
            if results and results[0].get("success", False) and results[0]["result"]["success"]:
                result_data = results[0]["result"]
                tentative_answer = result_data.get("tentative_answer")
                
                if tentative_answer and tentative_answer != "Unknown":
                    confidence = result_data.get("answer_confidence", 0.5)
                    
                    if tentative_answer not in answer_votes:
                        answer_votes[tentative_answer] = 0
                        answer_reasoning[tentative_answer] = []
                    
                    answer_votes[tentative_answer] += 1
                    answer_reasoning[tentative_answer].append({
                        "dimension": dimension,
                        "confidence": confidence,
                        "reasoning_snippet": result_data.get("answer_reasoning", "")[:100] + "..."
                    })
        
        # 计算投票权重
        total_votes = sum(answer_votes.values()) if answer_votes else 0
        vote_percentages = {
            answer: round(count / total_votes * 100, 1)
            for answer, count in answer_votes.items()
        } if total_votes > 0 else {}
        
        # 找到最受支持的尝试性答案
        most_supported = max(answer_votes.items(), key=lambda x: x[1])[0] if answer_votes else None
        
        return {
            "vote_distribution": answer_votes,
            "vote_percentages": vote_percentages,
            "most_supported_tentative_answer": most_supported,
            "detailed_reasoning": answer_reasoning
        }


class BatchTester:
    """批量测试器 - 专门用于多项选择题的批量测试"""
    
    def __init__(self, coordinator: MedicalQACoordinator):
        self.coordinator = coordinator
    
    def test_from_jsonl(self, file_path: str, max_questions: int = None) -> Dict[str, Any]:
        """从JSONL文件批量测试选择题"""
        
        results = []
        successful_queries = 0
        total_processed = 0
        correct_predictions = 0
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    if max_questions and total_processed >= max_questions:
                        break
                    
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        question_data = json.loads(line)
                        question_text = question_data.get('question', '')
                        correct_answer = question_data.get('answer_idx', '')
                        
                        logger.info(f"🔍 测试第 {line_num} 个问题: {question_text[:50]}...")
                        logger.info(f"📝 正确答案: {correct_answer}")
                        
                        result = self.coordinator.process_medical_question(question_data)
                        
                        # 检查预测是否正确
                        if result.get('success', False) and result.get('predicted_answer'):
                            successful_queries += 1
                            
                            predicted_answer = result['predicted_answer']
                            is_correct = (predicted_answer == correct_answer)
                            
                            if is_correct:
                                correct_predictions += 1
                            
                            result['is_correct'] = is_correct
                        
                        results.append(result)
                        total_processed += 1
                        
                        # 避免API限制
                        time.sleep(1)
                        
                    except json.JSONDecodeError as e:
                        logger.error(f"第 {line_num} 行JSON解析错误: {e}")
                        continue
                    except Exception as e:
                        logger.error(f"处理第 {line_num} 行时出错: {e}")
                        continue
            
            # 计算统计信息
            success_rate = successful_queries / total_processed if total_processed > 0 else 0
            accuracy = correct_predictions / successful_queries if successful_queries > 0 else 0
            
            summary = {
                "total_questions": total_processed,
                "successful_queries": successful_queries,
                "success_rate": round(success_rate, 4),
                "success_percentage": round(success_rate * 100, 2),
                "correct_predictions": correct_predictions,
                "accuracy": round(accuracy, 4),
                "accuracy_percentage": round(accuracy * 100, 2),
                "results": results
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"批量测试失败: {e}")
            return {
                "total_questions": 0,
                "successful_queries": 0,
                "success_rate": 0,
                "correct_predictions": 0,
                "accuracy": 0,
                "error": str(e)
            }
    
    def print_detailed_report(self, summary: Dict):
        """打印详细的测试报告"""
        print("\n" + "="*80)
        print("📊 批量测试结果详细报告")
        print("="*80)
        
        print(f"总问题数: {summary['total_questions']}")
        print(f"成功处理数: {summary['successful_queries']}")
        print(f"处理成功率: {summary['success_percentage']}%")
        print(f"正确预测数: {summary['correct_predictions']}")
        print(f"预测准确率: {summary['accuracy_percentage']}%")
        
        # 显示并行处理信息
        if summary.get('results'):
            first_result = next((r for r in summary['results'] if r.get('success')), None)
            if first_result and first_result.get('summary', {}).get('parallel_workers'):
                workers = first_result['summary']['parallel_workers']
                print(f"并行工作线程数: {workers}")
        
        if summary.get('results'):
            print(f"\n📋 前10个问题结果:")
            for i, result in enumerate(summary['results'][:10], 1):
                status = "✅" if result.get('success', False) else "❌"
                query_preview = result.get('question_data', {}).get('question', '')[:50] + "..."
                
                if result.get('success', False):
                    predicted = result.get('predicted_answer', 'N/A')
                    correct = result.get('correct_answer', 'N/A')
                    is_correct = "✅" if result.get('is_correct', False) else "❌"
                    final_confidence = result.get('final_answer', {}).get('final_confidence', 0)
                    dimensions_count = len(result.get('dimension_results', {}))
                    docs_count = result.get('summary', {}).get('total_retrieved_docs', 0)
                    processing_time = result.get('processing_time', 0)
                    
                    print(f"{i}. {status} {is_correct} 预测: {predicted} | 正确答案: {correct} | 置信度: {final_confidence:.2f} | 维度: {dimensions_count} | 文档: {docs_count} | 耗时: {processing_time}s | {query_preview}")
                else:
                    print(f"{i}. {status} 处理失败: {result.get('error', '未知错误')} | {query_preview}")
            
            # 显示思维链统计
            if summary['successful_queries'] > 0:
                print(f"\n🧠 思维链分析:")
                successful_results = [r for r in summary['results'] if r.get('success', False)]
                
                # 显示各维度思维链长度
                dimension_chain_lengths = {}
                for result in successful_results:
                    for dimension, results in result.get('dimension_results', {}).items():
                        if results and results[0].get("success", False) and results[0]["result"]["success"]:
                            chain = results[0]["result"].get("chain_of_thought", "")
                            if dimension not in dimension_chain_lengths:
                                dimension_chain_lengths[dimension] = []
                            dimension_chain_lengths[dimension].append(len(chain))
                
                for dimension, lengths in dimension_chain_lengths.items():
                    avg_length = sum(lengths) / len(lengths)
                    print(f"   {dimension}: 平均思维链长度 {avg_length:.0f} 字符")
                
                # 显示最终推理链长度
                final_reasoning_lengths = [len(r.get('final_answer', {}).get('final_reasoning', '')) for r in successful_results if r.get('final_answer', {}).get('final_reasoning')]
                if final_reasoning_lengths:
                    avg_final_length = sum(final_reasoning_lengths) / len(final_reasoning_lengths)
                    print(f"   最终推理链: 平均长度 {avg_final_length:.0f} 字符")
                
                # 显示平均处理时间
                processing_times = [r.get('processing_time', 0) for r in successful_results]
                avg_processing_time = sum(processing_times) / len(processing_times)
                print(f"   平均处理时间: {avg_processing_time:.2f} 秒")


def main():
    """主函数 - 专门用于批量测试"""
    
    # 检查API密钥
    if DEEPSEEK_API_KEY == "your-deepseek-api-key-here":
        print("⚠️  请设置DEEPSEEK_API_KEY环境变量")
        return
    
    try:
        # 初始化协调器（可配置并行工作线程数）
        # max_workers = input("请输入并行工作线程数 (默认5，建议3-8): ").strip()
        # max_workers = int(max_workers) if max_workers else 5
        max_workers = 5
        
        coordinator = MedicalQACoordinator(DEEPSEEK_API_KEY, max_workers=max_workers)
        batch_tester = BatchTester(coordinator)
        
        print("🚀 医学QA多智能体系统启动成功!")
        print(f"📚 RAG系统状态: {health_info()}")
        print(f"🔧 并行工作线程数: {max_workers}")
        
        while True:
            print("\n请选择操作:")
            print("1. 批量测试JSONL文件")
            print("2. 退出")
            
            choice = input("请输入选择 (1-2): ").strip()
            
            if choice == "1":
                file_path = input("请输入JSONL文件路径: ").strip()
                if not file_path:
                    print("文件路径不能为空")
                    continue
                
                if not os.path.exists(file_path):
                    print("文件不存在，请检查路径")
                    continue
                
                max_questions = input("最大处理问题数 (回车表示全部): ").strip()
                max_questions = int(max_questions) if max_questions else None
                
                print("开始批量测试...")
                summary = batch_tester.test_from_jsonl(file_path, max_questions)
                batch_tester.print_detailed_report(summary)
                
                # 保存完整结果
                timestamp = int(time.time())
                output_file = f"medical_qa_test_results_{timestamp}.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
                print(f"\n💾 完整测试结果已保存到: {output_file}")
                
            elif choice == "2":
                print("再见！")
                break
            else:
                print("无效选择，请重新输入")
                
    except Exception as e:
        print(f"❌ 系统初始化失败: {e}")
        print("请检查: 1) API密钥是否正确 2) 网络连接 3) 依赖包是否安装")


if __name__ == "__main__":
    main()