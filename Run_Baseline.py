# Run_Baseline_AllDatasets.py
import time
from tqdm import tqdm
import json
import os

from core import LocalModelClient
from utils import QADataset, MedDDxLoader


def parse_question_text(text, num_lines=4):
    lines = text.strip().split("\n")
    
    if not lines:
        return "", {}
    
    question = "\n".join(lines[:-num_lines]).strip()
    options = {}
    lines_to_process = lines[-num_lines:]
    
    for idx, line in enumerate(lines_to_process):
        if line.strip():
            option_key = chr(65 + idx)
            line = line.strip()
            if len(line) > 2 and line[1] == ':' and line[2] == ' ':
                option_content = line[3:].strip()
            elif len(line) >= 2 and line[1] == ':':
                option_content = line[2:].strip()
            else:
                option_content = line
            options[option_key] = option_content
    return question, options

    
def get_choices_num(dataset_name):
    if dataset_name in ["mmlu", "medqa", "MedDDx", "MedDDx-Basic", "MedDDx-Intermediate", "MedDDx-Expert"]:
        return 4
    elif dataset_name == "pubmedqa":
        return 3
    elif dataset_name == "bioasq":
        return 2
    else:
        return 4


def evaluate_dataset(dataset_name):
    llm_client = LocalModelClient()
    choices_nums = get_choices_num(dataset_name)

    if dataset_name.startswith("MedDDx"):
        ds = MedDDxLoader(dataset_name)
    else:
        ds = QADataset(dataset_name)

    n = min(53, len(ds))
    correct_count = 0

    for idx, d in tqdm(enumerate(ds), total=n, desc=f"Evaluating {dataset_name}"):

        if idx >= n:
            break

        
        Text = d.get('text', '')
        Answer = d.get('answer', '')

        Question, Options = parse_question_text(Text, choices_nums)

        # "Think step by step."
        system_prompt = (
            "You will receive a medical question. Please answer it."
            " Return the answer strictly in JSON format: {\"answer\": \"A\"} "
            "where the value is a single letter from the options (A/B/C/D)."
        )

        options_text = "\n".join([f"{key}. {value}" for key, value in Options.items()])
        user_prompt = f"[QUESTION]\n{Question}\n\n[OPTIONS]\n{options_text}\n\nReturn your answer in JSON format only."

        try:
            response, _ = llm_client.chat_completion(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )

            predicted_answer = "None"
            try:
                parsed = json.loads(response.strip())
                if "answer" in parsed and parsed["answer"].upper() in Options.keys():
                    predicted_answer = parsed["answer"].upper()
            except json.JSONDecodeError:
                pass

            if predicted_answer == Answer:
                correct_count += 1
                #print(f"✓ Question {idx + 1}/{n} - Correct! ({predicted_answer})")
            else:
                pass
                #print(f"✗ Question {idx + 1}/{n} - Wrong! (Predicted: {predicted_answer}, Answer: {Answer})")

        except Exception as e:
            print(f"✗ Question {idx + 1}/{n} - Processing failure: {e}")

    accuracy = correct_count / n if n > 0 else 0
    print(f"\n✅ {dataset_name} evaluation finished!")
    print(f"Number of problems processed: {n}")
    print(f"Number of correct answers: {correct_count}")
    print(f"Accuracy: {accuracy:.3%}")

    result = {
        "dataset": dataset_name,
        "num_problems": n,
        "num_correct": correct_count,
        "accuracy": accuracy
    }
    output_file = f"{dataset_name}_results.json"
    with open(output_file, "w") as f:
        json.dump(result, f, indent=4)
    print(f"Results saved to {output_file}\n")

def main():
    datasets = ["mmlu", "medqa", "pubmedqa", "bioasq", 'MedDDx-Basic', 'MedDDx-Intermediate', 'MedDDx-Expert']

    for dataset_name in datasets:
        evaluate_dataset(dataset_name)

if __name__ == "__main__":
    main()