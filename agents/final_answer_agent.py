import time
import re
import logging
from typing import Dict, Any, List, Set

# from core import BaseMedicalAgent, DeepSeekClient, AgentResponse, ErrorSeverity
from core import BaseMedicalAgent, BaseLLMClient, AgentResponse, ErrorSeverity
from config import AGENT_CONFIG

logger = logging.getLogger("GenerateFinalAnswersAgent")


class GenerateFinalAnswersAgent:

    def __init__(self, llm_client: BaseLLMClient):
        self.client = llm_client
        self.agent_name = "GenerateFinalAnswersAgent"

    
    def _collect_and_merge_docs(self, dimension_results: Dict) -> List[Dict[str, Any]]:
        """融合不同维度检索到的文档"""
        all_docs = []
        seen_ids: Set[str] = set()

        for dim, results in dimension_results.items():
            if not results or not isinstance(results, list):
                continue

            wrapper = results[0]
            result_data = wrapper.get("result") or wrapper.get("data") or {}
            if not result_data and wrapper.get("success") is True and wrapper.get("result") is None:
                result_data = wrapper


            deduped = result_data.get("deduped_sorted_docs") or result_data.get("deduped_docs") or result_data.get("dedupe_sorted_docs")
            if isinstance(deduped, list) and deduped:
                for d in deduped:
                    doc_id = str(d.get("id", "") or d.get("doc_id", "") or "")
                    if not doc_id:
                        doc_id = ("snippet:" + (d.get("text") or "")[:80]).strip()
                    if doc_id in seen_ids:
                        continue
                    seen_ids.add(doc_id)
                    all_docs.append({
                        "id": doc_id,
                        "score": float(d.get("score", 0.0)),
                        "source": d.get("source", "unknown"),
                        "text": (d.get("text") or "")[:1000]
                    })
                continue


            sub_q_info = result_data.get("sub_query_doc_info", []) or result_data.get("sub_queries_info", [])
            if isinstance(sub_q_info, list):
                for sq in sub_q_info:
                    for d in sq.get("docs", []):
                        doc_id = str(d.get("id", "") or "")
                        if not doc_id:
                            doc_id = ("snippet:" + (d.get("text") or "")[:80]).strip()
                        if doc_id in seen_ids:
                            continue
                        seen_ids.add(doc_id)
                        all_docs.append({
                            "id": doc_id,
                            "score": float(d.get("score", 0.0)),
                            "source": d.get("source", "unknown"),
                            "text": (d.get("text") or "")[:1000]
                        })

        
        all_docs.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return all_docs

    
    def _build_prompt(self, question: str, options: Dict[str, str], merged_docs: List[Dict[str, Any]]) -> Dict[str, str]:
        system_prompt = """You are a clinical expert. Based on the provided evidence documents, answer the multiple-choice question.

Please follow these instructions carefully:
- Carefully analyze the information in the evidence documents.
- If the evidence is insufficient, make the most reasonable judgment based on the available information.

IMPORTANT:
- Your response must consist of **two parts**:
  1. **Reasoning**: A detailed thought process, explaining why this answer is selected.
  2. **Answer**: A single uppercase letter (A, B, C, D, or E).

- The reasoning and answer must be in the exact format provided above.
- The answer must be a single uppercase letter (A, B, C, D, or E).
"""

        evidence_texts = []
        if merged_docs:
            for i, doc in enumerate(merged_docs[:10], 1):  # Limit to 10 documents
                snippet = doc.get("text", "")[:500]  # Take the first 500 characters
                evidence_texts.append(f"Document {i} [Relevance: {doc.get('score', 0):.3f}]: {snippet}")
        
        evidence_block = "\n".join(evidence_texts) if evidence_texts else "No relevant evidence documents."

        options_text = "\n".join([f"{k}. {v}" for k, v in options.items()])

        user_prompt = f"""Please answer the following clinical question:

Question: {question}

Options:
{options_text}

Relevant Evidence Documents:
{evidence_block}

Please provide your reasoning and answer based on the above evidence.

[OUTPUT REQUIREMENTS]
Provide output in strict JSON format ONLY, containing the following fields:
{{
    "Reasoning": "[Your detailed reasoning here]",
    "Answer": "[A single uppercase letter: A, B, C, D, or E]"
}}

CRITICAL RULES:
- Output ONLY the JSON object, with no additional text.
"""
        
        return {"system": system_prompt, "user": user_prompt}

    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse the LLM response, extracting reasoning and the final answer."""
        parsed = {
            "reasoning": None,
            "answer": None,
            "parse_success": False
        }
        
        try:
            # Method 1: Look for explicit answer labels
            answer_patterns = [
                r'Reasoning\s*[:：]\s*(.+?)(?=Answer|$)',  # Extract reasoning before "Answer"
                r'Answer\s*[:：]\s*([A-E])',  # Explicit answer section
                r'Final Answer\s*[:：]\s*([A-E])'  # Explicit final answer section
            ]
            
            for pattern in answer_patterns:
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    parsed["answer"] = match.group(1).upper()
                    parsed["parse_success"] = True
                    break
            
            # Method 2: If no explicit answer, search for uppercase letters (A-E)
            if not parsed["answer"]:
                letter_matches = re.findall(r'\b([A-E])\b', response.upper())
                if letter_matches:
                    # Take the last found letter (typically the final answer)
                    parsed["answer"] = letter_matches[-1]
                    parsed["parse_success"] = True
                    logger.info(f"Answer found via loose matching: {parsed['answer']}")
            
            # Extract reasoning part (if any clear label found)
            reasoning_match = re.search(r'Reasoning\s*[:：]\s*(.+?)(?=Answer|$)', response, re.DOTALL)
            if reasoning_match:
                parsed["reasoning"] = reasoning_match.group(1).strip()
            else:
                # If no clear label, treat the part before answer as reasoning
                if parsed["answer"]:
                    clean_reasoning = re.sub(r'Answer\s*[:：].*$', '', response, flags=re.IGNORECASE | re.DOTALL)
                    parsed["reasoning"] = clean_reasoning.strip()
                    
        except Exception as e:
            logger.error(f"Error parsing the response: {e}")
            
        return parsed

    
    def generate_final_answer(self, question: str, options: Dict[str, str], dimension_results: Dict) -> AgentResponse:
        start_time = time.time()
        try:
            # 1) Merge documents
            merged_docs = self._collect_and_merge_docs(dimension_results)
            logger.info(f"Merged document count: {len(merged_docs)}")

            # 2) Build prompt and call LLM
            prompts = self._build_prompt(question, options, merged_docs)

            response, api_metadata = self.client.chat_completion([
                {"role": "system", "content": prompts["system"]},
                {"role": "user", "content": prompts["user"]}
            ], temperature=AGENT_CONFIG.FINAL_ANSWER_TEMP)

            logger.info(f"LLM raw response: {response[:300]}...")

            # 3) Parse response
            parsed = self._parse_response(response)
            
            processing_time = time.time() - start_time
            
            if parsed["answer"]:
                logger.info(f"Successfully generated answer: {parsed['answer']}, Time taken: {processing_time:.2f}s")
            else:
                logger.warning(f"Failed to parse an answer, raw response: {response[:500]}")

            return AgentResponse(
                success=bool(parsed["answer"]),
                data={
                    "final_reasoning": parsed["reasoning"],
                    "final_answer": parsed["answer"],
                    "final_confidence": 1.0 if parsed["answer"] else 0.0,  # Simplified confidence
                    "raw_response": response,
                    "used_evidence_docs": merged_docs,
                    "parse_success": parsed["parse_success"]
                },
                metadata={
                    "agent": self.agent_name,
                    "processing_time": processing_time,
                    "api_metadata": api_metadata
                },
                processing_time=processing_time
            )

        except Exception as e:
            logger.error(f"Final answer generation failed: {e}", exc_info=True)
            return AgentResponse(
                success=False,
                data={},
                error=f"Final answer generation failed: {str(e)}",
                error_severity=ErrorSeverity.HIGH,
                metadata={"agent": self.agent_name},
                processing_time=time.time() - start_time
            )