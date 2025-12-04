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

        dimension_prompt = DIMENSION_PROMPTS.get(
            self.category,
            "Generate 1-2 specific medical sub-queries relevant to this medical question."
        )

        system_prompt = f"""You are a medical query specialist for the {self.category} dimension. Generate 1-2 specific, focused sub-queries that will help analyze the original multiple-choice question from your specialized perspective.

{dimension_prompt}

Output Requirement:
Generate exactly 1-2 specific sub-queries.
Return the result strictly as a valid JSON array of strings: 
["sub_query1", "sub_query2"]
"""

        user_prompt = f"""
[ORIGINAL QUESTION]
{original_query}

[AVAILABLE OPTIONS]
{chr(10).join([f"{key}. {value}" for key, value in options.items()])}

Based on the question and options above, generate the sub-queries for the {self.category} dimension.
"""

        try:
            response, _ = self.client.chat_completion([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ], temperature=temperature)

            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1
            if start_idx != -1 and end_idx != 0:
                json_str = response[start_idx:end_idx]
                sub_queries = json.loads(json_str)
                if isinstance(sub_queries, list) and len(sub_queries) >= 1:
                    return sub_queries[:2]


            # If parsing fails, return `original_query` directly.
            return [original_query]

        except Exception as e:
            logger.warning(f"{self.agent_name} Subquery generation failed: {e}, Original query returned")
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