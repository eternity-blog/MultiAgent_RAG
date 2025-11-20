# main.py
import os, time, json

from coordination import MedicalQACoordinator, BatchTester
# from config import DEEPSEEK_CONFIG, SYSTEM_CONFIG
from config import LOCAL_MODEL_CONFIG, SYSTEM_CONFIG
from rag_retriever import retrieve, make_rag_prompt, health_info


def main():
    """
    if DEEPSEEK_CONFIG.API_KEY == "your-deepseek-api-key-here":
        print("⚠️  请设置DEEPSEEK_API_KEY环境变量")
        return
    """
    print("🚀 医学QA多智能体系统启动中...")
    print("📝 使用本地模型: Qwen2.5-3B-Instruct")
    
    try:
        # coordinator = MedicalQACoordinator(DEEPSEEK_CONFIG.API_KEY, SYSTEM_CONFIG.MAX_WORKERS)
        coordinator = MedicalQACoordinator(max_workers=SYSTEM_CONFIG.MAX_WORKERS)
        batch_tester = BatchTester(coordinator)
        
        print("🚀 医学QA多智能体系统启动成功!")
        print(f"📚 RAG系统状态: {health_info()}")
        print(f"🔧 并行工作线程数: {SYSTEM_CONFIG.MAX_WORKERS}")
        print(f"🤖 使用模型: {LOCAL_MODEL_CONFIG.MODEL}")
        
        # 主循环逻辑
        while True:
            print("\n请选择操作:")
            print("1. 批量测试JSONL文件")
            print("2. 退出")
            
            choice = input("请输入选择 (1-2): ").strip()
            
            if choice == "1":
                file_path = input("请输入JSONL文件路径: ").strip()
                if not file_path or not os.path.exists(file_path):
                    print("文件路径无效或文件不存在")
                    continue
                
                max_questions = input("最大处理问题数 (回车表示全部): ").strip()
                max_questions = int(max_questions) if max_questions else None
                
                print("开始批量测试...")
                summary = batch_tester.test_from_jsonl(file_path, max_questions)
                batch_tester.print_detailed_report(summary)
                
                timestamp = int(time.time())
                output_file = f"medical_qa_test_results_{timestamp}.json"
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
                print(f"\n💾 完整测试结果已保存到: {output_file}")
                
            elif choice == "2":
                print("再见！")
                break
            else:
                print("无效选择，请重新输入")
                
    except Exception as e:
        # print(f"❌ 系统初始化失败: {e}")
        print(f"❌ 系统初始化失败: {e}")
        print("\n💡 故障排除提示:")
        print("1. 确保Ollama服务正在运行: `ollama serve`")
        print(f"2. 确保模型已下载: `ollama pull {LOCAL_MODEL_CONFIG.MODEL}`")
        print("3. 检查Ollama服务是否在 http://localhost:11434 可访问")

if __name__ == "__main__":
    main()
