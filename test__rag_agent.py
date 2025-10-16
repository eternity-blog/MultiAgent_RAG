# -*- coding: utf-8 -*-
"""
test__rag_agent.py - 专门用于测试rag_agent的脚本（使用OpenAI SDK版本）
"""

import os
import json
import sys
from rag_agent import DeepSeekClient, MedicalRAGAgent, BatchTester

def test_api_connection():
    """测试API连接是否正常"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    
    if not api_key or api_key == "your-deepseek-api-key-here":
        print("❌ 错误: DEEPSEEK_API_KEY 环境变量未设置")
        print("请执行: export DEEPSEEK_API_KEY='您的实际API密钥'")
        return False
    
    try:
        from openai import OpenAI
        
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )
        
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "You are a helpful assistant"},
                {"role": "user", "content": "请回复'连接成功'来确认API正常工作"},
            ],
            max_tokens=10,
            stream=False
        )
        
        result = response.choices[0].message.content
        print(f"✅ API连接测试成功: {result}")
        return True
        
    except Exception as e:
        print(f"❌ API连接测试失败: {e}")
        return False

def test_single_question():
    """测试单个问题"""
    # 首先测试API连接
    if not test_api_connection():
        return
    
    # 初始化
    api_key = os.getenv("DEEPSEEK_API_KEY")
    
    try:
        client = DeepSeekClient(api_key, "https://api.deepseek.com")
        agent = MedicalRAGAgent(client)
        
        # 测试数据
        test_question = {
            "question": "A junior orthopaedic surgery resident is completing a carpal tunnel repair with the department chairman as the attending physician. During the case, the resident inadvertently cuts a flexor tendon. The tendon is repaired without complication. The attending tells the resident that the patient will do fine, and there is no need to report this minor complication that will not harm the patient, as he does not want to make the patient worry unnecessarily. He tells the resident to leave this complication out of the operative report. Which of the following is the correct next action for the resident to take?",
            "options": {
                "A": "Disclose the error to the patient but leave it out of the operative report",
                "B": "Disclose the error to the patient and put it in the operative report", 
                "C": "Tell the attending that he cannot fail to disclose this mistake",
                "D": "Report the physician to the ethics committee",
                "E": "Refuse to dictate the operative report"
            },
            "answer": "Tell the attending that he cannot fail to disclose this mistake",
            "answer_idx": "C",
            "meta_info": "step1"
        }
        
        print("\n🧪 测试单个医学问题...")
        result = agent.process_medical_question(test_question)
        
        # 检查结果中是否有错误
        if 'error' in result:
            print(f"❌ 处理失败: {result['error']}")
            return
            
        print(f"\n✅ 测试结果:")
        print(f"预测答案: {result['predicted_answer']}")
        print(f"正确答案: {result['correct_idx']}")
        print(f"是否正确: {result['is_correct']}")
        print(f"置信度: {result['confidence']}")
        print(f"处理时间: {result['processing_time']}秒")
        print(f"检索文档数: {result['retrieved_docs_count']}")

        # 完整显示推理过程
        print(f"\n🧠 完整推理过程:")
        print("="*80)
        print(result['reasoning'])
        print("="*80)
        
        # 显示所有检索到的文档
        print(f"\n📚 检索到的所有文档:")
        for i, doc in enumerate(result.get('retrieved_docs', []), 1):
            print(f"  {i}. [相似度: {doc.get('score', 0):.4f}] {doc.get('snippet', '无摘要')}")
            if 'full_text' in doc:
                print(f"     完整内容: {doc['full_text']}")

        
    except Exception as e:
        print(f"❌ 系统初始化或处理失败: {e}")

def batch_test_jsonl(file_path, max_questions=10):
    """批量测试JSONL文件"""
    # 首先测试API连接
    if not test_api_connection():
        return
        
    api_key = os.getenv("DEEPSEEK_API_KEY")
    
    try:
        client = DeepSeekClient(api_key, "https://api.deepseek.com")
        agent = MedicalRAGAgent(client)
        tester = BatchTester(agent)
        
        print(f"\n📊 开始批量测试: {file_path}")
        summary = tester.test_from_jsonl(file_path, max_questions)
        tester.print_summary(summary)
        
        # 保存结果到文件
        output_file = f"test_results_{os.path.basename(file_path)}"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n💾 详细结果已保存到: {output_file}")
        
    except Exception as e:
        print(f"❌ 批量测试失败: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # 如果有命令行参数，执行批量测试
        file_path = sys.argv[1]
        max_questions = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        batch_test_jsonl(file_path, max_questions)
    else:
        # 否则测试单个问题
        test_single_question()