# coordination/batch_tester.py
import json
import time
import os
from typing import Dict, Any
import logging

from .coordinator import MedicalQACoordinator

logger = logging.getLogger("BatchTester")


class BatchTester:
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
