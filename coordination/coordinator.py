# coordination/coordinator.py
import time
import logging
from typing import Dict, List, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from core import LocalModelClient, AgentResponse
from config import SYSTEM_CONFIG
from agents import (
    NavigationAgent,
    DiseaseAgent, SymptomAgent, ExaminationAgent, TreatmentAgent, MechanismAgent,
    GenerateFinalAnswersAgent
)

from rag_retriever import retrieve, make_rag_prompt, health_info

logger = logging.getLogger("MedicalQACoordinator")


class MedicalQACoordinator:
    """
    def __init__(self, api_key: str, max_workers: int = None):
        if max_workers is None:
            max_workers = SYSTEM_CONFIG.MAX_WORKERS
            
        self.deepseek_client = DeepSeekClient()
        self.max_workers = max_workers
        
        # 初始化所有代理
        self._initialize_agents()
        self._check_rag_system()
    """
    
    def __init__(self, max_workers: int = None):
        if max_workers is None:
            max_workers = SYSTEM_CONFIG.MAX_WORKERS
            
        self.local_client = LocalModelClient()
        self.max_workers = max_workers
        
        self._initialize_agents()
        self._check_rag_system()

    
    def _initialize_agents(self):
        self.navigation_agent = NavigationAgent(self.local_client)
        
        self.disease_agent = DiseaseAgent(self.local_client)
        self.symptom_agent = SymptomAgent(self.local_client)
        self.examination_agent = ExaminationAgent(self.local_client)
        self.treatment_agent = TreatmentAgent(self.local_client)
        self.mechanism_agent = MechanismAgent(self.local_client)
        
        self.final_answer_agent = GenerateFinalAnswersAgent(self.local_client)
        
        self.agent_mapping = {
            "disease": self.disease_agent,
            "symptom": self.symptom_agent,
            "examination": self.examination_agent,
            "treatment": self.treatment_agent,
            "mechanism":self.mechanism_agent
        }

    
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


    def _process_selected_dimension_parallel(self, dimension: str, question: str, options: Dict[str, str]) -> Dict[str, Any]:
        """并行处理选中的维度"""
        try:
            logger.info(f"   并行处理 {dimension} 维度...")
        
            agent = self.agent_mapping.get(dimension)
            if not agent:
                logger.warning(f"   ⚠️ 未找到 {dimension} 维度的代理")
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

            deduped_docs = result.data.get("deduped_sorted_docs", [])
            deduped_docs_count = len(deduped_docs)

            logger.info(f"   维度 {dimension} 最终文档数（去重后）: {deduped_docs_count}")

            return {
                "dimension": dimension,
                "success": True,
                "result": {
                    "success": True,
                    "error": None,
                    "generated_sub_queries": result.data.get("generated_sub_queries", []),
                    "sub_query_doc_info": result.data.get("sub_query_doc_info", []),
                    "deduped_sorted_docs": deduped_docs,
                    "deduped_docs_count": deduped_docs_count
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
        处理医学选择题
        
        参数:
            question_data: 包含问题数据的字典
            
        返回:
            包含处理结果的字典
        """
        start_time = time.time()
        
        try:
            question = question_data["question"]
            options = question_data["options"]
            
            logger.info(f"🔍 开始处理选择题: {question[:100]}...")
            logger.info(f"📝 选项数量: {len(options)}")

            
            logger.info("🧭 第一步: 动态维度选择...")
            navigation_result = self.navigation_agent.select_dimensions(question, options)
            
            if not navigation_result.success:
                return {
                    "success": False,
                    "error": navigation_result.error,
                    "error_severity": navigation_result.error_severity.value if navigation_result.error_severity else "unknown",
                    "question_data": question_data,
                    "processing_time": round(time.time() - start_time, 2)
                }

            navigation_data = navigation_result.data
            selected_dimensions = navigation_data["selected_dimensions"]
            
            logger.info(f"✅ 维度选择完成: {selected_dimensions}")
            

            logger.info("🔄 第二步: 并行处理选中的维度...")
            dimension_results = {}

            
            # 使用线程池并行处理所有选中的维度
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(selected_dimensions))) as executor:
                # 提交所有选中维度处理任务
                future_to_dimension = {}
                for dimension in selected_dimensions:
                    future = executor.submit(
                        self._process_selected_dimension_parallel,
                        dimension, question, options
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
            

            logger.info("🎯 第三步: 生成最终答案和推理链...")
            final_answer_result = self.final_answer_agent.generate_final_answer(
                question, options, dimension_results
            )
            
            # 计算总体统计
            summary = self._generate_summary(dimension_results, navigation_data, final_answer_result=final_answer_result, question_data=question_data)
            
            # 构建最终结果
            result = {
                "success": True,
                "question_data": question_data,
                "navigation_analysis": navigation_data,
                "dimension_results": dimension_results,
                "final_answer": final_answer_result.data if final_answer_result.success else {},
                "summary": summary,
                "processing_time": round(time.time() - start_time, 2)
            }
            
            # 如果最终答案生成成功，添加预测信息
            if final_answer_result.success:
                predicted_answer = final_answer_result.data.get("final_answer")
                correct_answer = question_data.get("answer_idx", "")
                result["predicted_answer"] = predicted_answer
                result["correct_answer"] = correct_answer
                result["is_correct"] = (predicted_answer == correct_answer)
            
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

    
    def _generate_summary(self, dimension_results: Dict, navigation_data: Dict, final_answer_result: AgentResponse = None, question_data: Dict = None) -> Dict[str, Any]:
        total_dimensions = len(dimension_results)
        successful_dimensions = 0
        total_generated_sub_queries = 0
        total_retrieved_docs = 0

        for dimension, results in dimension_results.items():
            if not results or not results[0].get("success", False):
                continue

            result_data = results[0].get("result", {})
            if result_data.get("success", False):
                successful_dimensions += 1

            # 子查询数量统计
            generated_queries = result_data.get("generated_sub_queries") or []
            total_generated_sub_queries += len(generated_queries)

            # 检索文档数量统计
            deduped_docs_count = int(result_data.get("deduped_docs_count", 0) or 0)
            total_retrieved_docs += deduped_docs_count

        summary = {
            "selected_dimensions": list(dimension_results.keys()),
            "total_dimensions": total_dimensions,
            "successful_dimensions": successful_dimensions,
            "success_rate": successful_dimensions / total_dimensions if total_dimensions > 0 else 0.0,
            "total_generated_sub_queries": total_generated_sub_queries,
            "total_retrieved_docs": total_retrieved_docs,
            "parallel_workers": getattr(self, "max_workers", None)
        }

        # 如果有最终答案结果，加入相关统计
        if final_answer_result and final_answer_result.success:
            final_data = final_answer_result.data
            summary["final_answer"] = final_data.get("final_answer")
            summary["final_confidence"] = float(final_data.get("final_confidence", 0.0) or 0.0)
            summary["total_used_evidence_docs"] = len(final_data.get("used_evidence_docs", []))

            # 可选：判断最终答案是否正确（需要提供 question_data）
            if question_data:
                correct_answer = question_data.get("answer_idx")
                summary["final_answer_correct"] = (summary["final_answer"] == correct_answer)

        return summary