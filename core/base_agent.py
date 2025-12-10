# core/base_agent.py
import time
import logging
import json
import re
import ast
from typing import List, Dict

# from .client import DeepSeekClient
from .local_client import LocalModelClient
from .models import AgentResponse, ErrorSeverity
from config import SYSTEM_CONFIG
from utils import DIMENSION_PROMPTS, _Gen_Rev2_Triples


logger = logging.getLogger("BaseMedicalAgent")


class BaseMedicalAgent:
    """
    def __init__(self, deepseek_client: DeepSeekClient, agent_name: str, category: str):
        self.client = deepseek_client
        self.agent_name = agent_name
        self.category = category
    """
    
    def __init__(self, llm_client: LocalModelClient, agent_name: str, category: str):
        self.client = llm_client
        self.agent_name = agent_name
        self.category = category

    
    def _generate_sub_queries(self, original_query: str, options: Dict[str, str], temperature: float) -> List[str]:
        
        # 1. 获取特定维度的定义和示例 (从精简后的文件中)
        dimension_instruction = DIMENSION_PROMPTS.get(
            self.category,
            "Focus on generating relevant medical queries."
        )

        options_text = "\n".join([f"{key}. {value}" for key, value in options.items()])

        # [修改点 1] System Prompt: 极简，只定义角色
        system_prompt = "You are a medical research assistant."

        # [修改点 2] User Prompt: 包含核心 GOAL 指令
        # 结构：任务目标 -> 上下文 -> 维度聚焦 -> 格式要求
        user_prompt = f"""
[TASK]
Generate 1-3 specific search queries to help verify if the [Options] are the correct answer to the [Question].
The queries must link the clinical clues in the question to the provided options.

[CONTEXT]
Question: {original_query}
Options:
{options_text}

[DIMENSION REQUIREMENT]
{dimension_instruction}

[STRICT FORMAT]
- Output ONLY the queries.
- Start each line with a hyphen "- ".
- NO intro/outro text.
- NO JSON.
"""

        try:
            response, _ = self.client.chat_completion([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ], temperature=temperature)

            # --- 解析逻辑 (保持按行读取的逻辑不变) ---
            
            queries = []
            cleaned_response = response.replace("```json", "").replace("```text", "").replace("```", "")
            lines = cleaned_response.strip().split('\n')
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # 移除行首符号 (- * 1. 等)
                clean_line = re.sub(r'^[\-\*\•\d\.\)]+\s*', '', line).strip()
                clean_line = clean_line.strip('"').strip("'")
                
                # 简单过滤
                if len(clean_line) > 5 and clean_line not in ['[', ']', '{', '}']:
                    queries.append(clean_line)
            
            final_queries = queries[:3]

            if final_queries:
                return final_queries
            
            logger.warning(f"[{self.agent_name}] No valid queries extracted. Raw: {response[:100]}...")
            return [original_query]

        except Exception as e:
            logger.warning(f"{self.agent_name} Subquery generation failed: {e}, returning original query")
            return [original_query]

    
    def _process_dimension_analysis(self, original_query: str, options: Dict[str, str], temperature: float = 0.25) -> AgentResponse:
        start_time = time.time()

        try:
            logger.info(f"{self.agent_name} Generate subqueries（Dimension：{self.category}）...")
            sub_queries = self._generate_sub_queries(original_query, options, temperature=temperature)
            logger.info(f"{self.agent_name} generated {len(sub_queries)} subqueries: {sub_queries}")

            if not sub_queries:
                return AgentResponse(
                    success=False,
                    data={},
                    error="Subquery generation failed or returned an empty string.",
                    error_severity=ErrorSeverity.MEDIUM,
                    metadata={"agent": self.agent_name}
                )

            all_triplets = []

            # Call _Gen_Rev2_Triples for each subquery to generate triples.
            for sub_query in sub_queries:
                try:
                    filtered_triples = _Gen_Rev2_Triples(sub_query)
                    
                    if isinstance(filtered_triples, str):
                        try:
                            # Try parsing a string into a list
                            filtered_triples = json.loads(filtered_triples)
                        except json.JSONDecodeError:
                            try:
                                import ast
                                filtered_triples = ast.literal_eval(filtered_triples)
                            except:
                                # If parsing fails, log the error and skip.
                                logger.error(f"Unable to parse triplet string: {filtered_triples[:100]}")
                                continue
            
                    if isinstance(filtered_triples, list):
                        for triple in filtered_triples:
                            if isinstance(triple, list) and len(triple) == 3:
                                all_triplets.append(triple)
                            else:
                                logger.warning(f"The triplet format is incorrect: {triple}")
                    else:
                        logger.error(f"filtered_triples is not a list type: {type(filtered_triples)}")
                        
                except Exception as e:
                    logger.error(f"{self.agent_name} subquery '{sub_query}' failed to generate triplets: {e}")
                    continue

            # Remove duplicate triples and use (Head Entity, Relationship, Tail Entity) as the unique identifier.
            unique_triplets = []
            seen_triplets = set()
            for triplet in all_triplets:
                triplet_tuple = tuple(triplet)  # Convert [Head Entity, Relationship, Tail Entity] into a tuple.
                if triplet_tuple not in seen_triplets:
                    seen_triplets.add(triplet_tuple)
                    unique_triplets.append(triplet)

            processing_time = time.time() - start_time

            result_data = {
                "original_query": original_query,
                "category": self.category,
                "generated_sub_queries": sub_queries,
                "all_triplets": unique_triplets,
                "total_triplets": len(unique_triplets),
            }

            logger.info(
                f"{self.agent_name} Dimension processing complete, Subquery count: {len(sub_queries)}, Total number of triples generated: {len(unique_triplets)}, time consuming {processing_time:.2f}s"
            )

            return AgentResponse(
                success=True,
                data=result_data,
                metadata={
                    "agent": self.agent_name,
                    "processing_time": processing_time,
                    "sub_queries_count": len(sub_queries),
                    "total_triplets": len(unique_triplets)
                },
                processing_time=processing_time
            )

        except Exception as e:
            logger.exception(f"{self.agent_name} `_process_dimension_analysis` Error")
            return AgentResponse(
                success=False,
                data={},
                error=f"{self.agent_name} failed: {str(e)}",
                error_severity=ErrorSeverity.HIGH,
                metadata={"agent": self.agent_name},
                processing_time=time.time() - start_time
            )

    
    def process(self, original_query: str, options: Dict[str, str]) -> AgentResponse:
        raise NotImplementedError("Subclasses must implement the process method.")