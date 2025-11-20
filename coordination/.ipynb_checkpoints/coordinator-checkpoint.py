# coordination/coordinator.py
import time
import logging
from typing import Dict, List, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

# from core import DeepSeekClient, AgentResponse
from core import LocalModelClient, AgentResponse
from config import SYSTEM_CONFIG
from agents import (
    QuerySplitAgent, DiseaseAgent, SymptomAgent, 
    ExaminationAgent, TreatmentAgent, EthicsAgent, GenerateFinalAnswersAgent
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

    def __init__(self, max_workers: int = None):  # 移除api_key参数
        if max_workers is None:
            max_workers = SYSTEM_CONFIG.MAX_WORKERS
            
        # 使用本地模型客户端
        self.local_client = LocalModelClient()
        self.max_workers = max_workers
        
        # 初始化所有代理
        self._initialize_agents()
        self._check_rag_system()

    
    def _initialize_agents(self):
        """
        self.query_split_agent = QuerySplitAgent(self.deepseek_client)
        self.disease_agent = DiseaseAgent(self.deepseek_client)
        self.symptom_agent = SymptomAgent(self.deepseek_client)
        self.examination_agent = ExaminationAgent(self.deepseek_client)
        self.treatment_agent = TreatmentAgent(self.deepseek_client)
        self.ethics_agent = EthicsAgent(self.deepseek_client)
        self.final_answer_agent = GenerateFinalAnswersAgent(self.deepseek_client)
        """
        # 所有代理现在使用本地客户端
        self.query_split_agent = QuerySplitAgent(self.local_client)  # 传入本地客户端
        self.disease_agent = DiseaseAgent(self.local_client)
        self.symptom_agent = SymptomAgent(self.local_client)
        self.examination_agent = ExaminationAgent(self.local_client)
        self.treatment_agent = TreatmentAgent(self.local_client)
        self.ethics_agent = EthicsAgent(self.local_client)
        self.final_answer_agent = GenerateFinalAnswersAgent(self.local_client)
        
        self.agent_mapping = {
            "disease": self.disease_agent,
            "symptom": self.symptom_agent,
            "examination": self.examination_agent,
            "treatment": self.treatment_agent,
            "ethics": self.ethics_agent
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

            # 计算该维度的总文档数
            retrieved_docs_count = 0
            if result.success:
                # 从代理返回的数据中获取文档计数
                retrieved_docs_count = result.data.get("retrieved_docs_count", 0)
            
                # 如果代理没有返回文档计数，尝试从子查询文档信息计算
                if retrieved_docs_count == 0 and result.data.get("sub_query_doc_info"):
                    for doc_info in result.data.get("sub_query_doc_info", []):
                        retrieved_docs_count += len(doc_info.get("documents", []))
        
            logger.info(f"   维度 {dimension} 检索到 {retrieved_docs_count} 个文档")


            return {
                "dimension": dimension,
                "success": True,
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
            if results and results[0].get("success", False):
                result_data = results[0].get("result", {})

                if result_data.get("success", False):
                    successful_dimensions += 1
                
                    confidence = result_data.get("confidence", 0.5)
                    confidence_scores.append(confidence)
                
                    # 统计检索文档和子查询
                    docs_count = result_data.get("retrieved_docs_count", 0)
                    total_retrieved_docs += docs_count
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