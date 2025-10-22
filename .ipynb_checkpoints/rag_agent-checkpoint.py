# -*- coding: utf-8 -*-
"""
rag_agent.py - 直接调用的RAG代理系统
基于DeepSeek API实现完整Agent Workflow，用于MedQA评估
"""

import os
import json
import logging
import time
from typing import List, Dict, Optional, Tuple
import requests
import re

# 导入OpenAI SDK
from openai import OpenAI

# 导入RAG检索器
from rag_retriever import retrieve, make_rag_prompt, health_info

# 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key-here")
DEEPSEEK_API_URL = "https://api.deepseek.com"
MAX_RETRIEVAL = 6
MAX_CONTEXT_LENGTH = 4000

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(asctime)s - %(name)s - %(message)s'
)
logger = logging.getLogger("medical_rag_agent")


class DeepSeekClient:
    """使用OpenAI SDK处理与DeepSeek API的所有通信"""
    
    def __init__(self, api_key: str, base_url: str):
        # 验证API密钥
        self._validate_api_key(api_key)
        
        # 初始化OpenAI客户端
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        logger.info(f"初始化DeepSeek客户端，使用base_url: {base_url}")
    
    def _validate_api_key(self, api_key: str):
        """验证API密钥格式"""
        if not api_key or api_key == "your-deepseek-api-key-here":
            raise ValueError("API密钥未设置或仍为默认值，请设置DEEPSEEK_API_KEY环境变量")
        
        # DeepSeek API密钥通常以'sk-'开头
        if not api_key.startswith('sk-'):
            logger.warning(f"API密钥格式异常: {api_key[:8]}...，请确认密钥正确")
        else:
            logger.info(f"API密钥格式正确: {api_key[:8]}...")
    
    def chat_completion(self, messages: List[Dict], temperature: float = 0.3, 
                       max_tokens: int = 2048) -> str:
        """使用OpenAI SDK的聊天补全接口"""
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
            
            return content
            
        except Exception as e:
            logger.error(f"DeepSeek API调用失败: {e}")
            
            # 提供更具体的错误信息
            if "401" in str(e):
                raise Exception("API认证失败 (401)。请检查: 1) API密钥是否正确 2) API密钥是否过期 3) 账户是否有足够余额")
            elif "429" in str(e):
                raise Exception("API调用频率超限 (429)，请稍后重试")
            else:
                raise


class MedicalRAGAgent:
    """医学RAG代理 - 专门处理医学选择题"""
    
    def __init__(self, deepseek_client: DeepSeekClient):
        self.client = deepseek_client
    
    def process_medical_question(self, question_data: Dict) -> Dict:
        """
        处理医学选择题
        
        Args:
            question_data: 包含问题信息的字典
                {
                    "question": "问题文本",
                    "options": {"A": "选项A", "B": "选项B", ...},
                    "answer": "正确答案文本",
                    "answer_idx": "正确答案字母",
                    "meta_info": "额外信息"
                }
        
        Returns:
            包含预测结果和详细信息的字典
        """
        start_time = time.time()
        
        try:
            question = question_data["question"]
            options = question_data["options"]
            correct_answer = question_data.get("answer", "")
            correct_idx = question_data.get("answer_idx", "")
            
            # 获取有效选项列表
            valid_options = list(options.keys())

            # 1.检索相关文档，调用rag_retriever的retrieve函数
            retrieved_docs = retrieve(question, top_k=MAX_RETRIEVAL)
            logger.info(f"检索到 {len(retrieved_docs)} 段相关文档")
            
            # 2.构建专门的选择题prompt
            prompt = self._build_mcq_prompt(question, options, retrieved_docs)
            
            # 3.生成答案和推理
            messages = [
                {
                    "role": "system",
                    "content": "You are a professional medical expert specializing in answering medical multiple-choice questions. Please reason based on the provided medical knowledge and select the most appropriate answer."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
            response = self.client.chat_completion(messages, temperature=0.1)
            
            # 4.解析响应，提取预测答案
            predicted_answer, confidence, reasoning = self._parse_mcq_response(response, valid_options)
            
            # 5.计算准确性
            is_correct = self._check_accuracy(predicted_answer, correct_answer, correct_idx, valid_options)
            
            result = {
                "question": question,
                "predicted_answer": predicted_answer,
                "confidence": confidence,
                "reasoning": reasoning,
                "correct_answer": correct_answer,
                "correct_idx": correct_idx,
                "is_correct": is_correct,
                "valid_options": valid_options,
                "retrieved_docs_count": len(retrieved_docs),
                "processing_time": round(time.time() - start_time, 2),
                # 修改：输出全部检索到的文档，而不是只显示前3个
                "retrieved_docs": [
                    {
                        "id": doc["id"],
                        "score": round(doc["score"], 4),
                        "snippet": doc["snippet"][:100] + "..." if len(doc["snippet"]) > 100 else doc["snippet"],
                        "full_text": doc["text"][:500] + "..." if len(doc["text"]) > 500 else doc["text"]  # 新增：包含更多文本内容
                    }
                    for doc in retrieved_docs  # 移除切片，输出全部文档
                ]
            }
            
            logger.info(f"问题处理完成: 预测={predicted_answer}, 正确={correct_idx}, 准确={is_correct}")
            
            return result
            
        except Exception as e:
            logger.error(f"处理医学问题时出错: {e}")
            return {
                "question": question_data.get("question", ""),
                "error": str(e),
                "is_correct": False,
                "processing_time": round(time.time() - start_time, 2)
            }
    
    def _build_mcq_prompt(self, question: str, options: Dict, retrieved_docs: List[Dict]) -> str:
        """构建医学选择题的prompt，动态处理选项数量"""
    
        # 格式化选项
        options_text = "\n".join([f"{key}. {value}" for key, value in options.items()])
    
        # 获取有效的选项字母
        valid_options = list(options.keys())
        valid_options_str = ", ".join(valid_options)
    
        # 构建上下文
        context_texts = []
        for i, doc in enumerate(retrieved_docs[:4]):  # 提示词中仍然使用前4个文档，避免token超限
            context_texts.append(f"[Document {i+1}] {doc['text'][:500]}...")
    
        context_block = "\n\n".join(context_texts)
    
        # 动态提示模板
        prompt = f"""
As a medical expert, please answer the following multiple-choice question based on the medical knowledge provided.

Relevant Medical Knowledge:
{context_block}

Question:
{question}

Options:
{options_text}

Please follow this format:
1. First, conduct reasoning analysis, explaining the rationale for each option
2. Then select the most appropriate answer from the available options: {valid_options_str}
3. Finally, clearly state the answer in the following format:

Answer: [Option Letter]

Please ensure your selection is based on the provided medical knowledge and standard medical practice.
"""
        return prompt

    def _parse_mcq_response(self, response: str, valid_options: List[str]) -> Tuple[str, str, str]:
        """解析模型响应，提取答案、置信度和推理过程"""
    
        # 提取答案字母 - 只匹配有效的选项
        valid_pattern = r'Answer:\s*([' + ''.join(valid_options) + r'])'
        answer_match = re.search(valid_pattern, response, re.IGNORECASE)
        predicted_answer = answer_match.group(1).upper() if answer_match else "Unknown"
    
        # 如果答案不在有效选项中，标记为Unknown
        if predicted_answer not in valid_options:
            predicted_answer = "Unknown"
    
        # 评估置信度
        confidence_keywords = {
            "High": ["clearly", "definitely", "certainly", "without doubt", "obviously", "confident"],
            "Medium": ["likely", "probably", "tend to", "reasonable", "suggest"],
            "Low": ["uncertain", "maybe", "guess", "need more information", "possibly"]
        }
    
        confidence = "Medium"
        response_lower = response.lower()
        for conf_level, keywords in confidence_keywords.items():
            if any(keyword.lower() in response_lower for keyword in keywords):
                confidence = conf_level
                break
    
        # reasoning = response[:500] + "..." if len(response) > 500 else response
        reasoning = response
    
        return predicted_answer, confidence, reasoning

    def _check_accuracy(self, predicted: str, correct_answer: str, correct_idx: str, valid_options: List[str]) -> bool:
        """检查预测答案是否正确，考虑有效选项范围"""
        if not predicted or predicted == "Unknown":
            return False
    
        # 首先检查预测答案是否在有效选项范围内
        if predicted not in valid_options:
            return False
    
        # 然后尝试匹配答案字母
        if correct_idx and predicted.upper() == correct_idx.upper():
            return True
    
        # 如果字母不匹配，尝试匹配答案文本
        if correct_answer:
            predicted_lower = predicted.lower()
            correct_lower = correct_answer.lower()
        
            correct_words = set(correct_lower.split())
            predicted_words = set(predicted_lower.split())
            common_words = correct_words.intersection(predicted_words)
        
            if len(common_words) >= max(1, len(correct_words) * 0.5):
                return True
    
        return False


class BatchTester:
    """批量测试器"""
    
    def __init__(self, rag_agent: MedicalRAGAgent):
        self.agent = rag_agent
    
    def test_from_jsonl(self, file_path: str, max_questions: int = None) -> Dict:
        """从JSONL文件运行批量测试"""
        
        results = []
        correct_count = 0
        total_processed = 0
        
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
                        logger.info(f"处理第 {line_num} 个问题: {question_data['question'][:50]}...")
                        
                        result = self.agent.process_medical_question(question_data)
                        results.append(result)
                        
                        if result.get('is_correct', False):
                            correct_count += 1
                        
                        total_processed += 1
                        
                        # 稍微延迟以避免API限制
                        time.sleep(1)
                        
                    except json.JSONDecodeError as e:
                        logger.error(f"第 {line_num} 行JSON解析错误: {e}")
                        continue
                    except Exception as e:
                        logger.error(f"处理第 {line_num} 行时出错: {e}")
                        continue
            
            # 计算统计信息
            accuracy = correct_count / total_processed if total_processed > 0 else 0
            
            summary = {
                "total_questions": total_processed,
                "correct_answers": correct_count,
                "accuracy": round(accuracy, 4),
                "accuracy_percentage": round(accuracy * 100, 2),
                "results": results
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"批量测试失败: {e}")
            return {
                "total_questions": 0,
                "correct_answers": 0,
                "accuracy": 0,
                "error": str(e)
            }
    
    def print_summary(self, summary: Dict):
        """打印测试摘要"""
        print("\n" + "="*80)
        print("📊 批量测试结果摘要")
        print("="*80)
        
        print(f"总问题数: {summary['total_questions']}")
        print(f"正确答案数: {summary['correct_answers']}")
        print(f"准确率: {summary['accuracy_percentage']}%")
        
        print(f"\n详细结果:")
        for i, result in enumerate(summary['results'][:10], 1):  # 只显示前10个
            status = "✅" if result.get('is_correct', False) else "❌"
            print(f"{i}. {status} 预测: {result.get('predicted_answer', '未知')} | "
                  f"正确: {result.get('correct_idx', '未知')} | "
                  f"置信度: {result.get('confidence', '未知')}")
            
            # 显示检索到的文档信息
            docs_count = result.get('retrieved_docs_count', 0)
            print(f"   检索文档数: {docs_count}")


def interactive_demo(rag_agent: MedicalRAGAgent):
    """交互式演示"""
    print("🎯 医学RAG代理系统 - 交互模式")
    print("输入 'quit' 退出程序")
    print("-" * 50)
    
    while True:
        try:
            # 获取用户输入
            question = input("\n💬 请输入医学问题: ").strip()
            
            if question.lower() in ['quit', 'exit', '退出']:
                print("感谢使用！再见！")
                break
                
            if not question:
                print("问题不能为空，请重新输入。")
                continue
            
            # 模拟选项（在实际使用中，这些应该从数据中获取）
            options = {
                "A": "Option A description",
                "B": "Option B description", 
                "C": "Option C description",
                "D": "Option D description",
                "E": "Option E description"
            }
            
            print("请为这个问题提供选项（按回车跳过使用默认选项）:")
            for key in options:
                user_option = input(f"{key}: ").strip()
                if user_option:
                    options[key] = user_option
            
            # 构建问题数据
            question_data = {
                "question": question,
                "options": options,
                "answer": "",  # 在实际测试中，这里应该是正确答案
                "answer_idx": "",  # 正确答案字母
                "meta_info": "interactive"
            }
            
            # 处理问题
            print("🔄 处理中...")
            result = rag_agent.process_medical_question(question_data)
            
            # 显示结果
            print("\n" + "="*60)
            print("🤖 RAG代理回答")
            print("="*60)
            print(f"问题: {result['question']}")
            print(f"\n预测答案: {result.get('predicted_answer', '未知')}")
            print(f"置信度: {result.get('confidence', '未知')}")
            print(f"\n推理过程:\n{result.get('reasoning', '无')}")
            print(f"\n检索文档数: {result.get('retrieved_docs_count', 0)}")
            
            # 显示所有检索到的文档
            print(f"\n📚 检索到的所有文档:")
            for i, doc in enumerate(result.get('retrieved_docs', []), 1):
                print(f"  {i}. [相似度: {doc.get('score', 0):.4f}] {doc.get('snippet', '无摘要')}")
                if 'full_text' in doc:
                    print(f"     完整内容: {doc['full_text']}")
            
            print(f"\n处理时间: {result.get('processing_time', 0)}秒")
            
        except KeyboardInterrupt:
            print("\n\n程序被用户中断。再见！")
            break
        except Exception as e:
            print(f"\n❌ 处理过程中出现错误: {e}")

def main():
    """主函数"""
    
    # 检查API密钥
    if DEEPSEEK_API_KEY == "your-deepseek-api-key-here":
        print("⚠️  请设置DEEPSEEK_API_KEY环境变量")
        return
    
    # 初始化客户端和代理
    deepseek_client = DeepSeekClient(DEEPSEEK_API_KEY, DEEPSEEK_API_URL)
    rag_agent = MedicalRAGAgent(deepseek_client)
    batch_tester = BatchTester(rag_agent)
    
    print("🚀 医学RAG代理系统启动成功!")
    print(f"📚 RAG系统状态: {health_info()}")
    
    while True:
        print("\n请选择模式:")
        print("1. 交互式问答")
        print("2. 批量测试JSONL文件") 
        print("3. 退出")
        
        choice = input("请输入选择 (1-3): ").strip()
        
        if choice == "1":
            interactive_demo(rag_agent)
        elif choice == "2":
            file_path = input("请输入JSONL文件路径: ").strip()
            if not file_path:
                print("文件路径不能为空")
                continue
            
            max_questions = input("最大测试问题数 (回车表示全部): ").strip()
            max_questions = int(max_questions) if max_questions else None
            
            print("开始批量测试...")
            summary = batch_tester.test_from_jsonl(file_path, max_questions)
            batch_tester.print_summary(summary)
            
            # 保存完整结果到文件
            output_file = f"test_results_{os.path.basename(file_path)}"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"\n💾 完整结果已保存到: {output_file}")
            
        elif choice == "3":
            print("再见！")
            break
        else:
            print("无效选择，请重新输入")

if __name__ == "__main__":
    main()