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
            
            valid_dim_triplets = []
            
            for wrapper in results:
                if not wrapper.get("success", False):
                    continue
                
                raw_triplets = wrapper.get("result", {}).get("all_triplets", [])
                
                for item in raw_triplets:
                    if len(item) == 3:
                        head, rel, tail = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
                        
                        if not head or not rel or not tail:
                            continue
                            
                        if "none" in (head.lower(), rel.lower(), tail.lower()):
                            continue
                            
                        valid_dim_triplets.append([head, rel, tail])

            if valid_dim_triplets:
                dimension_triplets[dim] = valid_dim_triplets
        
        return dimension_triplets

    
    def _format_triplets_for_prompt(self, dimension_triplets: Dict[str, List[List[str]]]) -> str:
        if not dimension_triplets:
            return "No triplets provided from any dimension."
        
        formatted_text = ""
        MAX_TRIPLETS_PER_DIM = 50
        
        for dim, triplets in dimension_triplets.items():
            formatted_text += f"\n=== SOURCE DIMENSION: {dim.upper()} ===\n"
            
            if not triplets:
                formatted_text += "(No data provided)\n"
                continue
            
            display_triplets = triplets[:MAX_TRIPLETS_PER_DIM]
            
            for i, triplet in enumerate(display_triplets, 1):
                head, rel, tail = triplet
                formatted_text += f"{i}. ({head}, {rel}, {tail})\n"
            
            if len(triplets) > MAX_TRIPLETS_PER_DIM:
                formatted_text += f"... [Warning: {len(triplets) - MAX_TRIPLETS_PER_DIM} more triplets truncated to save space]\n"
        
        return formatted_text


    def _build_fusion_prompt(self, query: str, formatted_triplets: str, dimension_keys: List[str]) -> Dict[str, str]:
        
        is_multi_dimension = len(dimension_keys) > 1
        dim_list_str = ", ".join(dimension_keys)

        json_instruction = """
Output Format (strict JSON only):
{
    "reasoning_trace": "Step-by-step analysis. Explain how you deduplicated entities, resolved conflicts, or refined vague terms.",
    "fused_triplets": [
        ["Head Entity", "Relationship", "Tail Entity"],
        ...
    ],
    "fusion_summary": "Brief summary of the consolidated medical evidence."
}
IMPORTANT: Output ONLY valid JSON. No markdown fencing (```json) is required, but if used, ensure strict JSON syntax.
"""

        if is_multi_dimension:
            task_description = "Cross-Dimensional Knowledge Synthesis"
            system_prompt = f"""You are a strict Medical Evidence Integrator. You have received knowledge retrieval results from {len(dimension_keys)} dimensions: {dim_list_str}.
Your goal is to MERGE these fragmented facts into a unified, high-precision knowledge set to answer the specific query.

[CORE PRINCIPLES]
1. **Deduplication**: Merge identical facts (e.g., [A, causes, B] and [A, leads to, B] -> merge into one).
2. **Conflict Resolution**: If Dimension A and Dimension B contradict, prioritize the source with higher **clinical specificity** or standard textbook definition.
3. **Relevance Filter**: STRICTLY discard any triplets that are irrelevant to the user's specific question.
4. **Connectivity**: If Dim A provides X->Y and Dim B provides Y->Z, preserve this chain to show X->Y->Z.
"""
            user_specific_instructions = """
[FUSION EXECUTION STEPS]
1. Analyze the User Query to understand the "Target Unknown".
2. Filter the Input Triplets: Keep only those that help differentiate options or confirm the diagnosis.
3. Merge & Standardize: Unify entity names to standard medical terminology (e.g., "stomach pain" -> "Abdominal Pain").
4. Output the final minimal set of fused triplets.
"""

        else:
            task_description = "Single-Source Data Refinement"
            system_prompt = f"""You are a Medical Data Analyst. You have received raw retrieval data from a single dimension: {dim_list_str}.
Your goal is to CLEAN, STANDARDIZE, and REFINE these triplets.

[CORE PRINCIPLES]
1. **NO HALLUCINATION**: Do NOT invent new triplets that are not supported by the input or standard medical consensus.
2. **Precision**: Convert vague relationships into precise medical predicates (e.g., change "related to" to "causes" or "is symptom of" if clearly supported).
3. **Filtering**: Remove noise, redundant entries, or triplets that contain empty/meaningless values (like "None").
4. **Consistency**: Ensure the triplets are logically consistent with the patient's presentation in the query.
"""
            user_specific_instructions = """
[REFINEMENT EXECUTION STEPS]
1. Review the Input Triplets against the User Query.
2. discard irrelevant noise.
3. Standardize entities (e.g., capitalize Disease names, unify symptom descriptions).
4. Return the refined list.
"""

        user_prompt = f"""
[USER QUERY]
{query}

[RAW EVIDENCE DATA]
{formatted_triplets}

{user_specific_instructions}

{json_instruction}
"""

        return {"system": system_prompt, "user": user_prompt}

    
    def _parse_fusion_response(self, response: str) -> Dict[str, Any]:
        result = {
            "fused_triplets": [], 
            "fusion_summary": "Parse failed", 
            "reasoning_trace": "",
            "parse_success": False
        }

        try:
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            parsed = None
            if start_idx != -1 and end_idx != 0:
                json_candidate = response[start_idx:end_idx]
                try:
                    parsed = json.loads(json_candidate)
                except:
                    try:
                        import ast
                        parsed = ast.literal_eval(json_candidate)
                    except:
                        pass
            
            if parsed:
                result["fused_triplets"] = parsed.get("fused_triplets", [])
                result["fusion_summary"] = parsed.get("fusion_summary", "")
                result["reasoning_trace"] = parsed.get("reasoning_trace", "")
                result["parse_success"] = True
            
            else:
                logger.warning(f"Fusion JSON parsing failed, attempting Regex extraction. Raw len: {len(response)}")
                import re
                
                triplet_pattern = r'[\[\(]\s*["\'](.*?)["\']\s*,\s*["\'](.*?)["\']\s*,\s*["\'](.*?)["\'][\]\)]'
                found_triplets = re.findall(triplet_pattern, response)
                
                if found_triplets:
                    cleaned_triplets = [list(t) for t in found_triplets]
                    
                    summary_match = re.search(r'(?i)summary[:\s]*(.*)', response)
                    
                    result["fused_triplets"] = cleaned_triplets
                    result["fusion_summary"] = summary_match.group(1).strip() if summary_match else "Extracted via Regex"
                    result["reasoning_trace"] = "Extracted via Regex from unstructured response"
                    result["parse_success"] = True
                    logger.info(f"Regex recovered {len(cleaned_triplets)} triplets from failed JSON.")

            validated_triplets = []
            if result["fused_triplets"] and isinstance(result["fused_triplets"], list):
                for triplet in result["fused_triplets"]:
                    if isinstance(triplet, (list, tuple)) and len(triplet) == 3:
                        head, rel, tail = str(triplet[0]).strip(), str(triplet[1]).strip(), str(triplet[2]).strip()
                        if head and rel and tail and "none" not in (head.lower(), rel.lower(), tail.lower()):
                            validated_triplets.append([head, rel, tail])
            
            result["fused_triplets"] = validated_triplets
            return result
            
        except Exception as e:
            logger.error(f"Failed to parse fusion response: {e}, raw response: {response[:200]}")
            return result

            
    def fuse_dimension_knowledge(self, query: str, dimension_results: Dict[str, Any]) -> AgentResponse:
        start_time = time.time()
        
        try:
            logger.info("Starting cross-dimensional knowledge fusion...")
            
            dimension_triplets = self._extract_and_normalize_triplets(dimension_results)
            
            if not dimension_triplets:
                logger.warning("No triplets available for fusion")
                return AgentResponse(
                    success=True,
                    data={
                        "fused_triplets": [],
                        "fusion_summary": "No triplets available for fusion",
                        "reasoning_trace": "Skipped due to empty input",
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

            response, api_metadata = self.client.chat_completion([
                {"role": "system", "content": prompts["system"]},
                {"role": "user", "content": prompts["user"]}
            ], temperature=self.temperature)
            
            fusion_result = self._parse_fusion_response(response)
            
            processing_time = time.time() - start_time
            
            result_data = {
                "fused_triplets": fusion_result["fused_triplets"],
                "fusion_summary": fusion_result["fusion_summary"],
                "reasoning_trace": fusion_result["reasoning_trace"],
                "original_dimension_triplet_counts": original_counts,
                "total_original_triplets": total_original,
                "total_fused_triplets": len(fusion_result["fused_triplets"]),
                "parse_success": fusion_result["parse_success"]
            }
            
            if fusion_result["parse_success"]:
                trace_preview = fusion_result["reasoning_trace"][:100].replace('\n', ' ')
                logger.info(f"Fusion Reasoning: {trace_preview}...")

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