# -*- coding: utf-8 -*-
"""
test__Medical_QA_Agents_sys.py - 精简版（删除 debug_choice_detection、移除中文样例）
"""

import os
import sys
import time
import re
import logging

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Medical_QA_Agents_sys import MedicalQACoordinator, DeepSeekClient

# 配置日志
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger("MedicalQA_Test")


def extract_options(text: str) -> dict:
    """
    从文本中提取选择题选项，返回字母->选项文本的字典。
    - 支持 A. / A) / A: / A： 等多种格式
    - 自动忽略过短或噪音匹配
    """
    if not text or not text.strip():
        return {}

    pattern = r'(?ms)(?:^|\n)\s*([A-Z])\s*[\.\)\：\:－\-]?\s*(.+?)(?=(?:\n\s*[A-Z]\s*[\.\)\：\:－\-])|\Z)'
    matches = re.findall(pattern, text)

    options = {}
    for key, val in matches:
        key = key.upper()
        val = re.sub(r'^[\:\-\.\)\s]+', '', val.strip())
        val = re.sub(r'[\s]+$', '', val)
        if len(val) < 2:
            continue
        options[key] = val

    # 备用：单行行内格式 A)B)C)
    if not options:
        inline_pattern = r'([A-Z])\)\s*([^A-Z]+?)(?=(?:[A-Z]\)|$))'
        inline_matches = re.findall(inline_pattern, text)
        for key, val in inline_matches:
            key = key.upper()
            val = val.strip()
            if len(val) < 2:
                continue
            options[key] = val

    return dict(sorted(options.items(), key=lambda x: x[0]))


def test_api_connection():
    """测试API连接"""
    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key or api_key == "your-deepseek-api-key-here":
        print("❌ Error: DEEPSEEK_API_KEY not set in environment variables.")
        return False

    try:
        client = DeepSeekClient(api_key, "https://api.deepseek.com")
        response, _ = client.chat_completion([
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Reply 'Connection OK'."}
        ], max_tokens=10)

        print(f"✅ API connection test successful: {response.strip()}")
        return True
    except Exception as e:
        print(f"❌ API connection failed: {e}")
        return False


def test_choice_detection(coordinator):
    """测试选择题检测功能"""
    test_cases = [
        {
            "name": "MedQA standard format",
            "query": """A junior orthopaedic surgery resident is completing a carpal tunnel repair with the department chairman as the attending physician. During the case, the resident inadvertently cuts a flexor tendon. The tendon is repaired without complication. The attending tells the resident that the patient will do fine, and there is no need to report this minor complication that will not harm the patient, as he does not want to make the patient worry unnecessarily. He tells the resident to leave this complication out of the operative report. Which of the following is the correct next action for the resident to take?
A. Disclose the error to the patient but leave it out of the operative report
B. Disclose the error to the patient and put it in the operative report
C. Tell the attending that he cannot fail to disclose this mistake
D. Report the physician to the ethics committee
E. Refuse to dictate the operative report""",
            "expected_options": 5
        },
        {
            "name": "Single-line format",
            "query": "What is the treatment for hypertension? A) Medication B) Diet C) Exercise D) All of the above",
            "expected_options": 4
        }
    ]

    print("\n🧪 Testing choice detection...")
    for case in test_cases:
        print(f"\n{'='*50}")
        print(f"Test: {case['name']}")
        print(f"{'='*50}")

        extracted = extract_options(case["query"])

        print(f"Detected as MCQ: {bool(extracted)}")
        print(f"Options detected: {len(extracted)} (Expected: {case['expected_options']})")
        print(f"Extracted options: {extracted}")

        if len(extracted) == case["expected_options"]:
            print("✅ Test Passed")
        else:
            print("❌ Test Failed")


def test_single_question():
    """测试完整问答流程"""
    if not test_api_connection():
        return

    api_key = os.getenv("DEEPSEEK_API_KEY")
    coordinator = MedicalQACoordinator(api_key)

    # 测试选项识别
    test_choice_detection(coordinator)

    # 测试完整问答
    test_question = """A junior orthopaedic surgery resident is completing a carpal tunnel repair with the department chairman as the attending physician. During the case, the resident inadvertently cuts a flexor tendon. The tendon is repaired without complication. The attending tells the resident that the patient will do fine, and there is no need to report this minor complication that will not harm the patient, as he does not want to make the patient worry unnecessarily. He tells the resident to leave this complication out of the operative report. Which of the following is the correct next action for the resident to take?
A. Disclose the error to the patient but leave it out of the operative report
B. Disclose the error to the patient and put it in the operative report
C. Tell the attending that he cannot fail to disclose this mistake
D. Report the physician to the ethics committee
E. Refuse to dictate the operative report"""

    print(f"\n🚀 Processing test question...")
    start = time.time()

    try:
        result = coordinator.process_medical_query(test_question)
        elapsed = time.time() - start
        print(f"\n✅ Process completed in {elapsed:.2f}s")

        if result['success']:
            print(f"Question Type: {result['question_type']}")
            if result['question_type'] == 'multiple_choice':
                print(f"Detected Options: {result.get('options', {})}")
                print(f"Answer Aggregation: {result.get('answer_aggregation', {})}")

                system_answer = None
                if result.get('answer_aggregation'):
                    system_answer = result['answer_aggregation'].get('most_supported_answer')

                if not system_answer:
                    patterns = [
                        r'FINAL ANSWER:\s*([A-Z])',
                        r'Answer:\s*([A-Z])'
                    ]
                    for p in patterns:
                        m = re.search(p, result.get('comprehensive_answer', ''), re.IGNORECASE)
                        if m:
                            system_answer = m.group(1).upper()
                            break

                print(f"System Answer: {system_answer}")
                print(f"Expected Answer: C")
                print(f"Correct: {system_answer == 'C'}")

            print("\n📊 Summary:")
            summary = result.get('summary', {})
            print(f"  Total subqueries: {summary.get('total_subqueries', 0)}")
            print(f"  Successful analyses: {summary.get('successful_analyses', 0)}")
            print(f"  Avg confidence: {summary.get('average_confidence', 0):.3f}")

            comp = result.get('comprehensive_answer', '')
            print(f"\n💡 Comprehensive answer preview:\n{comp[:500]}{'...' if len(comp)>500 else ''}")

        else:
            print(f"❌ Processing failed: {result.get('error')}")

    except Exception as e:
        print(f"❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_single_question()