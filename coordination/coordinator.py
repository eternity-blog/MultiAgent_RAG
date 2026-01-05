import sys, os
import time
import logging
import json
import ast
from typing import Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

kga_path = "/root/autodl-tmp/KGARevion"
if kga_path not in sys.path:
    sys.path.append(kga_path)
    print(f"Added {kga_path} to sys.path")

try:
    from KGARevion_Call import preload_kga_model
except ImportError as e:
    print(f"❌ Critical Error: Could not import KGARevion_Call from {kga_path}. Check file existence.")
    raise e

# from core import DeepSeekClient
from core import LocalModelClient
from config import SYSTEM_CONFIG
from agents import (
    NavigationAgent,
    DiseaseAgent, SymptomAgent, ExaminationAgent, TreatmentAgent, MechanismAgent,
    CrossDimen_Fusion_Agent,
)

from utils import _Gen_FinalAnswer


logger = logging.getLogger("MedicalQACoordinator")


class MedicalQACoordinator:
    """
    def __init__(self, api_key: str, max_workers: int = None):
        if max_workers is None:
            max_workers = SYSTEM_CONFIG.MAX_WORKERS
            
        self.deepseek_client = DeepSeekClient()
        self.max_workers = max_workers
        
        self._initialize_agents()
    """
    
    def __init__(self, max_workers: int = None):
        if max_workers is None:
            max_workers = SYSTEM_CONFIG.MAX_WORKERS

        self.local_client = LocalModelClient()
        self.max_workers = max_workers

        logger.info("⚡ [Coordinator] Preloading Triplets Extraction Model (KGARevion)...")
        if preload_kga_model():
            logger.info("✅ KGARevion Model Preloaded Successfully.")
        else:
            logger.error("❌ KGARevion Model Preload Failed! OOM risk is high.")

        self._initialize_agents()

    
    def _initialize_agents(self):
        self.navigation_agent = NavigationAgent(self.local_client)

        self.disease_agent = DiseaseAgent(self.local_client)
        self.symptom_agent = SymptomAgent(self.local_client)
        self.examination_agent = ExaminationAgent(self.local_client)
        self.treatment_agent = TreatmentAgent(self.local_client)
        self.mechanism_agent = MechanismAgent(self.local_client)

        self.fusion_agent = CrossDimen_Fusion_Agent(self.local_client)

        self.agent_mapping = {
            "disease": self.disease_agent,
            "symptom": self.symptom_agent,
            "examination": self.examination_agent,
            "treatment": self.treatment_agent,
            "mechanism": self.mechanism_agent
        }

        
    def _process_selected_dimension_parallel(self, dimension: str, question: str, options: Dict[str, str]) -> Dict[str, Any]:
        try:
            logger.info(f"并行处理 {dimension} 维度...")

            agent = self.agent_mapping.get(dimension)
            if not agent:
                logger.warning(f"⚠️ 未找到 {dimension} 维度的代理")
                return {
                    "dimension": dimension,
                    "success": False,
                    "error": f"未找到 {dimension} 维度的代理"
                }

            result = agent.process(question, options)

            if not result.success:
                return {
                    "dimension": dimension,
                    "success": False,
                    "error": result.error
                }

            generated_sub_queries = result.data.get("generated_sub_queries", [])
            all_triplets = result.data.get("all_triplets", [])
            total_triplets = result.data.get("total_triplets", 0)

            logger.info(f"维度 {dimension} 生成的三元组数量: {total_triplets}")

            return {
                "dimension": dimension,
                "success": True,
                "result": {
                    "success": True,
                    "error": None,
                    "generated_sub_queries": generated_sub_queries,
                    "all_triplets": all_triplets,
                    "total_triplets": total_triplets,
                }
            }

        except Exception as e:
            logger.error(f"维度 {dimension} 处理异常: {str(e)}")
            return {
                "dimension": dimension,
                "success": False,
                "error": str(e)
            }

    
    def _convert_triplets_to_string(self, triplets):
        if not triplets:
            return ""
        
        if isinstance(triplets, str):
            return triplets
        
        if isinstance(triplets, list):
            try:
                triplet_strings = []
                for triplet in triplets:
                    if isinstance(triplet, list) and len(triplet) == 3:
                        # 标准三元组格式 [Head Entity, Relationship, Tail Entity]
                        head_entity, relationship, tail_entity = triplet
                        # 清理字符串中的特殊字符
                        head_entity = str(head_entity).replace('\n', ' ').replace('"', "'").strip()
                        relationship = str(relationship).replace('\n', ' ').replace('"', "'").strip()
                        tail_entity = str(tail_entity).replace('\n', ' ').replace('"', "'").strip()
                        triplet_str = f"({head_entity}, {relationship}, {tail_entity})"
                        triplet_strings.append(triplet_str)
                    elif isinstance(triplet, tuple) and len(triplet) == 3:
                        head_entity, relationship, tail_entity = triplet
                        head_entity = str(head_entity).replace('\n', ' ').replace('"', "'").strip()
                        relationship = str(relationship).replace('\n', ' ').replace('"', "'").strip()
                        tail_entity = str(tail_entity).replace('\n', ' ').replace('"', "'").strip()
                        triplet_str = f"({head_entity}, {relationship}, {tail_entity})"
                        triplet_strings.append(triplet_str)
                    elif isinstance(triplet, str):
                        triplet_strings.append(triplet.strip())
                    else:
                        triplet_strings.append(str(triplet).strip())
                
                # 用分号和空格连接所有三元组
                return "; ".join(triplet_strings)
            except Exception as e:
                logger.error(f"将三元组转换为字符串失败: {e}")
                return json.dumps(triplets, ensure_ascii=False)
        
        return str(triplets)

    
    def _prepare_triplets_for_kga_revion(self, triplets):
        # 转换为字符串格式
        triplets_str = self._convert_triplets_to_string(triplets)
        
        # 确保字符串不为空
        if not triplets_str.strip():
            triplets_str = "No triplets available"
        
        return triplets_str

    
    def _extract_answer_from_response(self, response: Any) -> Dict[str, Any]:
        if response is None:
            logger.warning("响应为 None")
            return {
                "answer": "None", 
                "raw_response": None,
                "parse_success": False
            }
        
        try:
            response_processed = response.strip().replace('\n', '').replace('\"', '')
            
            logger.info(f'处理后的响应前100字符: {response_processed[:100]}...')
               
            predict_answer = 'None'
            
            if "Answer: " in response_processed:
                answer_index = response_processed.find("Answer: ")
                predict_answer = response_processed[answer_index + len("Answer: "):].strip()[0]
        
            
            predict_answer = predict_answer.strip()
            
            logger.info(f"预测答案: {predict_answer}")
            
            return {
                "answer": predict_answer,
                "raw_response": response,
                "parse_success": predict_answer in ['A', 'B', 'C', 'D']
            }
            
        except Exception as e:
            logger.error(f"答案提取失败: {e}", exc_info=True)
            return {
                "answer": "None",
                "raw_response": response_str if 'response_str' in locals() else str(response),
                "parse_success": False,
                "error": str(e)
            }

            
    def process_medical_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理医学选择题"""
        start_time = time.time()

        try:
            question = question_data["question"]
            options = question_data["options"]

            logger.info(f"🔍 开始处理选择题: {question[:100]}...")
            logger.info(f"📝 选项数量: {len(options)}")

            # Step 1
            logger.info("🧭 第一步: 动态维度选择...")
            navigation_result = self.navigation_agent.select_dimensions(
                question, options
            )

            if not navigation_result.success:
                return {
                    "success": False,
                    "error": navigation_result.error,
                    "error_severity": (
                        navigation_result.error_severity.value
                        if navigation_result.error_severity
                        else "unknown"
                    ),
                    "question_data": question_data,
                    "processing_time": round(time.time() - start_time, 2)
                }

            navigation_data = navigation_result.data
            selected_dimensions = navigation_data["selected_dimensions"]

            logger.info(f"✅ 维度选择完成: {selected_dimensions}")

            # Step 2
            logger.info("🔄 第二步: 并行处理选中的维度...")
            dimension_results: Dict[str, Any] = {}

            with ThreadPoolExecutor(
                max_workers=min(self.max_workers, len(selected_dimensions))
            ) as executor:
                future_to_dimension = {}
                for dimension in selected_dimensions:
                    future = executor.submit(
                        self._process_selected_dimension_parallel,
                        dimension,
                        question,
                        options
                    )
                    future_to_dimension[future] = dimension

                for future in as_completed(future_to_dimension):
                    dimension = future_to_dimension[future]
                    try:
                        result = future.result()
                        dimension_results[dimension] = [result]
                        logger.info(f"✅ {dimension} 维度处理完成")
                    except Exception as e:
                        logger.error(f"❌ {dimension} 维度处理失败: {e}")
                        dimension_results[dimension] = [{
                            "dimension": dimension,
                            "success": False,
                            "error": str(e)
                        }]

            
            # Step 3
            logger.info("🔗 Step 3: Cross-dimension knowledge fusion...")

            if dimension_results:
                fusion_result = self.fusion_agent.fuse_dimension_knowledge(
                    question, dimension_results
                )

                if not fusion_result.success:
                    logger.warning(f"Cross-dimension fusion failed, will use original triplets: {fusion_result.error}")
                    fusion_data = {
                        "fused_triplets": [],
                        "fusion_summary": f"Fusion failed: {fusion_result.error}",
                        "reasoning_trace": "",
                        "fusion_success": False
                    }
                else:
                    fusion_data = fusion_result.data
                    fusion_data["fusion_success"] = True
                    logger.info(f"✅ 跨维度知识融合完成, 结果为 {len(fusion_data['fused_triplets'])} fused triplets")

            else: # 如果没有维度返回三元组，则跳过这一步
                logger.warning(f"No triplets from any Dimension, pass it.")
                fusion_data = {
                    "fused_triplets": [],
                    "fusion_summary": f"Fusion failed: {fusion_result.error}",
                    "reasoning_trace": "",
                    "fusion_success": False
                }
            

            '''
            fusion_data = {
                "fused_triplets": [],
                "fusion_summary": f"for ablation",
                "reasoning_trace": "",
                "fusion_success": False
            }'''
                

            # Step 4
            logger.info("🎯 第四步: 使用 Gen_FinalAnswer 生成最终答案...")
            
            # 提取融合后的三元组
            fused_triplets = fusion_data.get("fused_triplets", [])
            logger.info(f"融合三元组类型: {type(fused_triplets)}")

            
            # 如果没有融合后的三元组，回退到原始维度三元组
            if not fused_triplets:
                logger.info("没有融合后的三元组，使用原始维度三元组...")
                all_triplets = []
                seen_triplets = set()
                
                for dim, results in dimension_results.items():
                    if not results or not isinstance(results, list):
                        continue
                        
                    wrapper = results[0]
                    if wrapper.get("success", False):
                        result_data = wrapper.get("result")
                        triplets = result_data.get("all_triplets", [])
                        if triplets and isinstance(triplets, list):
                            for triplet in triplets:
                                if isinstance(triplet, list) and len(triplet) == 3:
                                    triplet_tuple = tuple(triplet)
                                    if triplet_tuple not in seen_triplets:
                                        seen_triplets.add(triplet_tuple)
                                        all_triplets.append(triplet)

                
                fused_triplets = all_triplets
                fusion_data["triplet_source"] = "original"
            else:
                fusion_data["triplet_source"] = "fused"
            
            logger.info(f"使用 {len(fused_triplets)} 个三元组生成最终答案")
            
            # 构建完整的查询文本（问题和选项）
            options_text = "\n".join([f"{key}. {value}" for key, value in options.items()])
            full_query = f"{question}\n\nOptions:\n{options_text}"
            
            # 调用 Gen_FinalAnswer 生成最终答案
            try:
                triplets_str = self._prepare_triplets_for_kga_revion(fused_triplets)
                logger.info(f"转换后的三元组字符串前200字符: {triplets_str[:200]}")
            
                raw_response = _Gen_FinalAnswer(triplets_str, full_query)
                #print("*@*"*80)
                #print(raw_response)
                #print("*@*"*80)
                logger.info(f"_Gen_FinalAnswer类型: {type(raw_response)}")
                
                if raw_response is None:
                    raise Exception("Gen_FinalAnswer 返回 None")
                
                # 从响应中获取答案
                answer_result = self._extract_answer_from_response(raw_response)
                
                # 构建最终答案数据
                final_answer_data = {
                    "final_answer": answer_result.get("answer", "None"),
                    "final_confidence": 1.0 if answer_result.get("parse_success", False) else 0.0,
                    "raw_response": answer_result.get("raw_response", ""),
                    "used_triplets": fused_triplets,
                    "triplet_source": fusion_data["triplet_source"],
                    "parse_success": answer_result.get("parse_success", False)
                }
                
                if answer_result.get("error"):
                    final_answer_data["error"] = answer_result["error"]
                
                logger.info(f"✅ 最终答案生成完成: {final_answer_data.get('final_answer', 'None')}")
                
            except Exception as e:
                logger.error(f"最终答案生成失败: {e}", exc_info=True)
                final_answer_data = {
                    "final_answer": "None",
                    "final_confidence": 0.0,
                    "error": str(e),
                    "used_triplets": fused_triplets
                }

            result: Dict[str, Any] = {
                "success": True,
                "navigation_analysis": navigation_data,
                "dimension_results": dimension_results,
                "cross_dimension_fusion": fusion_data,
                "final_answer": final_answer_data,
                "processing_time": round(time.time() - start_time, 2)
            }

            logger.info(f"✅ 问题处理完成，总耗时: {result['processing_time']}秒")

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
