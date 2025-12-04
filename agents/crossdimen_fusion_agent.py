# agents/crossdimen_fusion_agent.py
import json
import time
import logging
from typing import Dict, Any, List, Tuple, Set

# from core import DeepSeekClient, AgentResponse, ErrorSeverity
from core import LocalModelClient, AgentResponse, ErrorSeverity
from config import AGENT_CONFIG


logger = logging.getLogger("CrossDimenFusionAgent")


class CrossDimen_Fusion_Agent:
    """
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
        self.agent_name = "CrossDimen_Fusion_Agent"
        self.temperature = AGENT_CONFIG.CROSS_DIMEN_FUSION_TEMP
    """
    
    def __init__(self, llm_client: LocalModelClient):
        self.client = llm_client
        self.agent_name = "CrossDimen_Fusion_Agent"
        self.temperature = AGENT_CONFIG.CROSS_DIMEN_FUSION_TEMP

        
    def _extract_and_normalize_triplets(self, dimension_results: Dict[str, Any]) -> Dict[str, List[List[str]]]:
        dimension_triplets = {}
        
        for dim, results in dimension_results.items():
            if not results or not isinstance(results, list):
                continue
            
            wrapper = results[0]
            if not wrapper.get("success", False):
                logger.warning(f"{dim} Failed")
                continue  # 跳过当前维度，继续下一个维度
            
            result_data = wrapper.get("result")

            triplets = result_data.get("all_triplets", [])
            
            if not triplets:
                logger.warning(f"⚠️ {dim} did not return a triple")
                continue  # 跳过当前维度，继续下一个维度
            
            if isinstance(triplets, list):
                # Ensure each triplet is in standard format [Head Entity, Relationship, Tail Entity]
                normalized_triplets = []
                for triplet in triplets:
                    if isinstance(triplet, list) and len(triplet) == 3:
                        normalized_triplets.append([
                            str(triplet[0]).strip(),
                            str(triplet[1]).strip(),
                            str(triplet[2]).strip()
                        ])
                
                if normalized_triplets:
                    dimension_triplets[dim] = normalized_triplets
                    logger.info(f"Extracted {len(normalized_triplets)} triplets from dimension {dim}")
        
        return dimension_triplets

    
    def _format_triplets_for_prompt(self, dimension_triplets: Dict[str, List[List[str]]]) -> str:
        if not dimension_triplets:
            return "No triplets provided from any dimension."
        
        formatted_text = ""
        for dim, triplets in dimension_triplets.items():
            formatted_text += f"\n=== {dim.upper()} Dimension ===\n"
            
            if not triplets:
                formatted_text += "No triplet information.\n"
                continue
            
            for i, triplet in enumerate(triplets, 1):
                subject, predicate, obj = triplet
                formatted_text += f"{i}. [Head Entity: {subject}, Relationship: {predicate}, Tail Entity: {obj}]\n"
            
            if len(triplets) > 10:
                formatted_text += f"... and {len(triplets) - 10} more triplets\n"
        
        return formatted_text


    def _build_fusion_prompt(self, query: str, formatted_triplets: str, dimension_keys: List[str]) -> Dict[str, str]:
        
        is_multi_dimension = len(dimension_keys) > 1
        dim_list_str = ", ".join(dimension_keys)

        json_instruction = """
Output Format (strict JSON only):
{
    "fused_triplets": [
        ["Head Entity", "Relationship", "Tail Entity"],
        ...
    ],
    "fusion_summary": "Brief explanation of the fusion/reasoning process"
}
IMPORTANT: Output ONLY JSON, no additional explanations or text.
"""

        if is_multi_dimension:
            task_description = "Cross-Dimensional Knowledge Fusion"
            system_prompt = f"""You are a medical knowledge integration expert. You have received data from {len(dimension_keys)} different dimensions ({dim_list_str}).
Your goal is to MERGE these sources into a unified, non-redundant knowledge graph representation.

Your Core Tasks:
1. **Deduplication**: Merge identical facts even if phrased slightly differently across dimensions.
2. **Conflict Resolution**: If dimensions contradict, prefer the more specific/clinical source.
3. **Bridge Connections**: Link concepts from Dimension A with Dimension B to form longer chains (e.g., A->B in dim1, B->C in dim2 => A->B->C).
4. **Terminology Standardization**: Unify entities to standard medical terms.
"""
            user_specific_instructions = """
[FUSION TASK - MULTI SOURCE]
1. Identify and merge overlapping information across dimensions.
2. Connect complementary information to build a complete picture.
3. Eliminate redundancies (e.g., "causes diabetes" vs "can lead to diabetes" -> merge to "causes").
4. Ensure the output directly answers the query intent.
"""

        else:
            task_description = "Deep Intradimensional Reasoning"
            system_prompt = f"""You are a medical knowledge reasoning expert. You have received data from a single dimension ({dim_list_str}).
Since there is only one source, your goal is NOT fusion, but **REASONING and ENHANCEMENT**.

Your Core Tasks:
1. **Inferential Expansion**: Discover *implicit* relationships. (e.g., If A->B and B->C, explicitly generate A->C if medically valid).
2. **Logic Completion**: Fill in missing logical steps based on medical common sense and the provided context.
3. **Refinement**: Convert loose or verbose text into precise, high-value [Head, Relation, Tail] triplets.
4. **Self-Consistency**: Remove any internal contradictions within the extracted data.
"""
            user_specific_instructions = """
[REASONING TASK - SINGLE SOURCE]
1. Focus on discovering hidden connections *within* the provided triplets.
2. If the triplets imply a conclusion not explicitly stated as a triplet, generate the new triplet.
3. Make vague relationships precise (e.g., change "related to" to "causes" or "is symptom of" if context supports it).
4. Do not hallucinate external facts, but deduce logical consequences from the input.
"""

        user_prompt = f"""Please analyze the medical query and the provided knowledge triplets to perform {task_description}.

[ORIGINAL QUERY]
{query}

[INPUT TRIPLETS]
{formatted_triplets}

{user_specific_instructions}

{json_instruction}
"""

        return {"system": system_prompt, "user": user_prompt}

    '''
    def _build_fusion_prompt(self, query: str, formatted_triplets: str) -> Dict[str, str]:        
        system_prompt = """You are a medical knowledge integration expert. Your task is to analyze medical knowledge triplets from different dimensions, discover cross-dimensional relationships, and generate integrated, high-quality medical knowledge triplets.

Your integration capabilities include:
1. **Deduplication**: Merge triplets that express the same medical fact with different wording
2. **Relationship Discovery**: Connect medical concepts across different dimensions to form complete medical knowledge chains
3. **Inferential Expansion**: Deduce implicit medical relationships based on existing triplets
4. **Contradiction Detection**: Identify and resolve contradictory information across dimensions
5. **Knowledge Enhancement**: Replace vague expressions with precise medical terminology

Output Requirements:
1. Output ONLY in JSON format containing two fields:
   - "fused_triplets": List of fused triplets
   - "fusion_summary": Brief explanation of the fusion process (max 100 words)
2. Each triplet must be in [Head Entity, Relationship, Tail Entity] format
3. Use standard medical terminology to ensure medical accuracy
4. Fused triplets should be more refined yet more comprehensive than original triplets
"""

        user_prompt = f"""Please analyze the following medical query and the knowledge triplets from different dimensions, and perform cross-dimensional information fusion:

[ORIGINAL QUERY]
{query}

[ORIGINAL TRIPLETS FROM EACH DIMENSION]
{formatted_triplets}

[FUSION TASK]
1. Analyze triplets from all dimensions to discover conceptual connections
2. Merge identical or similar triplets to eliminate redundancy
3. Deduce important implicit medical relationships based on existing triplets
4. Ensure fused triplets comprehensively support answering the query
5. Use precise medical terminology, avoiding vague expressions

Please output the fused triplets, which should be more refined, complete, and accurate than the original triplets.

Output Format (strict JSON only):
{{
    "fused_triplets": [
        ["Head Entity1", "Relationship1", "Tail Entity1"],
        ["Head Entity2", "Relationship2", "Tail Entity2"],
        ...
    ],
    "fusion_summary": "Brief explanation of the fusion process"
}}

IMPORTANT: Output ONLY JSON, no additional explanations or text.
"""

        return {"system": system_prompt, "user": user_prompt}
    '''

    
    def _parse_fusion_response(self, response: str) -> Dict[str, Any]:
        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx == -1 or end_idx == 0:
                logger.error("No JSON object found in response")
                return {
                    "fused_triplets": [], 
                    "fusion_summary": "Parse failed",
                    "parse_success": False
                }
            
            json_str = response[start_idx:end_idx]
            parsed = json.loads(json_str)

            
            fused_triplets = parsed.get("fused_triplets", [])
            fusion_summary = parsed.get("fusion_summary", "")
            

            validated_triplets = []
            for triplet in fused_triplets:
                if isinstance(triplet, list) and len(triplet) == 3:
                    validated_triplets.append([
                        str(triplet[0]).strip(),
                        str(triplet[1]).strip(),
                        str(triplet[2]).strip()
                    ])
            
            return {
                "fused_triplets": validated_triplets,
                "fusion_summary": fusion_summary,
                "parse_success": True
            }
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"Failed to parse fusion response: {e}, raw response: {response[:200]}")
            return {
                "fused_triplets": [],
                "fusion_summary": f"Parse failed: {str(e)}",
                "parse_success": False
            }

            
    def fuse_dimension_knowledge(self, query: str, dimension_results: Dict[str, Any]) -> AgentResponse:
        start_time = time.time()
        
        try:
            logger.info("Starting cross-dimensional knowledge fusion...")
            
            # 1. Extract triplets from each dimension
            dimension_triplets = self._extract_and_normalize_triplets(dimension_results)
            
            if not dimension_triplets:
                logger.warning("No triplets available for fusion")
                return AgentResponse(
                    success=True,
                    data={
                        "fused_triplets": [],
                        "fusion_summary": "No triplets available for fusion",
                        "original_dimension_counts": {}
                    },
                    metadata={
                        "agent": self.agent_name,
                        "processing_time": time.time() - start_time
                    }
                )
            
            original_counts = {dim: len(triplets) for dim, triplets in dimension_triplets.items()}
            total_original = sum(original_counts.values())
            logger.info(f"Extracted {total_original} triplets from {len(dimension_triplets)} dimensions")
            

            formatted_triplets = self._format_triplets_for_prompt(dimension_triplets)
            

            dimension_keys = list(dimension_triplets.keys())
            prompts = self._build_fusion_prompt(query, formatted_triplets, dimension_keys)
            
            # prompts = self._build_fusion_prompt(query, formatted_triplets)
            
            response, api_metadata = self.client.chat_completion([
                {"role": "system", "content": prompts["system"]},
                {"role": "user", "content": prompts["user"]}
            ], temperature=self.temperature)
            
            logger.info(f"Cross-dimension fusion LLM response: {response[:300]}...")
            

            fusion_result = self._parse_fusion_response(response)
            
            processing_time = time.time() - start_time
            

            result_data = {
                "fused_triplets": fusion_result["fused_triplets"],
                "fusion_summary": fusion_result["fusion_summary"],
                "original_dimension_triplet_counts": original_counts,
                "total_original_triplets": total_original,
                "total_fused_triplets": len(fusion_result["fused_triplets"]),
                "parse_success": fusion_result["parse_success"]
            }
            
            logger.info(
                f"Cross-dimension fusion completed: Original {total_original} → Fused {len(fusion_result['fused_triplets'])} "
                f"triplets, Time: {processing_time:.2f}s"
            )
            
            return AgentResponse(
                success=True,
                data=result_data,
                metadata={
                    "agent": self.agent_name,
                    "processing_time": processing_time,
                    "api_metadata": api_metadata
                },
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"Cross-dimension fusion failed: {e}", exc_info=True)
            return AgentResponse(
                success=False,
                data={},
                error=f"Cross-dimension fusion failed: {str(e)}",
                error_severity=ErrorSeverity.MEDIUM,
                metadata={"agent": self.agent_name},
                processing_time=time.time() - start_time
            )
