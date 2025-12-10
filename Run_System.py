# Run_System.py
import json
import time
import os
from datetime import datetime
from tqdm import tqdm

from utils import QADataset, MedDDxLoader

from coordination import MedicalQACoordinator
from config import LOCAL_MODEL_CONFIG, SYSTEM_CONFIG


def parse_question_text(text, num_lines=4):
    lines = text.strip().split("\n")
    
    if not lines:
        return "", {}
    
    question = "\n".join(lines[:-num_lines]).strip()  # Get all lines except the last num_lines.
    
    options = {}
    lines_to_process = lines[-num_lines:]
    
    for idx, line in enumerate(lines_to_process):
        if line.strip():
            # (A, B, C, D)
            option_key = chr(65 + idx)
            
            line = line.strip()
            if len(line) > 2 and line[1] == ':' and line[2] == ' ':
                # "A: content"
                option_content = line[3:].strip()
            elif len(line) >= 2 and line[1] == ':':
                # "A:content"
                option_content = line[2:].strip()
            else:
                # keep the same
                option_content = line
            
            options[option_key] = option_content
    
    return question, options


def save_result_to_json(question_data, result, correct_answer, correct_answer_content, processing_time, question_index=None):    
    output_data = {
        "metadata": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question_index": question_index,
            "total_processing_time": processing_time,
            "success": result.get("success", False)
        },
        "question_data": question_data,
        "correct_answer": {
            "Answer": correct_answer,
            "Answer_Content": correct_answer_content
        },
        "pipeline_result": {
            "success": result.get("success", False),
            "navigation_analysis": result.get("navigation_analysis", {}),
            "dimension_results": result.get("dimension_results", {}),
            "cross_dimension_fusion": result.get("cross_dimension_fusion", {}),
            "final_answer": result.get("final_answer", {}),
            "processing_time": result.get("processing_time", 0)
        }
    }
    
    if result.get("success", False):
        final_answer = result.get("final_answer", {})
        predicted_answer = final_answer.get("final_answer", "None")
        
        output_data["answer_comparison"] = {
            "predicted_answer": predicted_answer,
            "correct_answer": correct_answer,
            "is_correct": predicted_answer == correct_answer,
            "parse_success": final_answer.get("parse_success", False),
            "raw_response_length": len(final_answer.get("raw_response", "")),
            "processed_response_length": len(final_answer.get("processed_response", ""))
        }
        
        if final_answer.get("raw_response"):
            output_data["answer_comparison"]["raw_response_preview"] = final_answer.get("raw_response", "")[:500]

    else:
        output_data["pipeline_result"]["error"] = result.get("error", "")
        output_data["pipeline_result"]["error_severity"] = result.get("error_severity", "unknown")

    
    output_dir = "pipeline_results2"
    os.makedirs(output_dir, exist_ok=True)
    
    if question_index is not None:
        filename = f"question_{question_index:04d}_result.json"
    else:
        filename = f"question_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
    
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    return filepath


def export_batch_summary(dataset_name: str, results_list: list):
    output_dir = "results_MedDDx-Basic_llama2:13b"
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{dataset_name}_summary_{timestamp}.txt"
    filepath = os.path.join(output_dir, filename)

    total = len(results_list)
    correct_count = sum(1 for pred, true in results_list if pred == true)
    accuracy = correct_count / total if total > 0 else 0.0

    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("\n")
            f.write(f"Accuracy: {accuracy:.2%} ({correct_count}/{total})")
            
            f.write("\nPredicted\tCorrect\n")
            f.write("-" * 20 + "\n")
            
            for pred, true_val in results_list:
                f.write(f"{pred}\t{true_val}\n")
            
        print(f"📄 Results have been exported to: {filepath}")
    except Exception as e:
        print(f"⚠️ Exporting summary results failed: {e}")


def main():
    coordinator = MedicalQACoordinator(max_workers=SYSTEM_CONFIG.MAX_WORKERS)

    datasets = ["mmlu", "medqa", "pubmedqa", "bioasq", 'MedDDx', 'MedDDx-Basic', 'MedDDx-Intermediate', 'MedDDx-Expert']
    datasets_testing = "medqa"

    # mmlu、medqa、MedDDx 为 4；pubmedqa 为 3；bioasq 为 2
    choices_nums = 4
    
    ds = QADataset(datasets_testing)
    #ds = MedDDxLoader(datasets_testing)
    
    n = min(5, len(ds))
    accurate_count = 0
    batch_results = []

    for idx, d in tqdm(enumerate(ds),  total=n, desc=f'Evaluating data'):

        if idx >= n:
            break

        
        if 'text' in d and 'answer' in d:
            Text = d['text']
            Answer = d['answer']
            # Answer_Content = d['answer_content']
            Answer_Content = "None"

        Question, Options = parse_question_text(Text, choices_nums)

        question_dict = {
            "question": Question,
            "options": Options
        }

        start_time = time.time()
        result = coordinator.process_medical_question(question_dict)
        end_time = time.time()

        filepath = save_result_to_json(
            question_data=question_dict,
            result=result,
            correct_answer=Answer,
            correct_answer_content=Answer_Content,
            processing_time=end_time - start_time,
            question_index=idx + 1
        )

        predicted_answer = "None"
        if result.get("success", False):
            final_answer = result.get("final_answer", {})
            predicted_answer = final_answer.get("final_answer", "None")
            
            if predicted_answer == Answer:
                accurate_count += 1
                print(f"✓ Question {idx + 1}/{n} - Correct!")
            else:
                print(f"✗ Question {idx + 1}/{n} - Wrong! (Predicted: {predicted_answer}, Answer: {Answer})")
        else:
            print(f"✗ Question {idx + 1}/{n} - Processing failure")
        
        batch_results.append((predicted_answer, Answer))
        
        print(f"The results have been saved to: {filepath}")

    
    accuracy = accurate_count / n if n > 0 else 0
    print(f"\n✅ Job finished！")
    print(f"Number of problems processed: {n}")
    print(f"Number of correct answers: {accurate_count}")
    print(f"Accuracy: {accuracy:.3%}")
    print(f"The results are saved in {filepath}")

    if batch_results:
        export_batch_summary(datasets_testing, batch_results)


if __name__ == "__main__":
    main()