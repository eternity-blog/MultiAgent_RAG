import json
import os, sys

from utils import QADataset, _Gen_Rev2_Triples

# sys.path.append("/root/autodl-tmp/KGARevion")


def print_samples(loader_class, dataset_names, tag):
    for name in dataset_names:
        print(f"\n========== Dataset: {name} ==========")
        try:
            loader = loader_class(name)
            n = min(1, len(loader))
            print(f"nums_samples: {len(loader)}")
            for i in range(n):
                item = loader[i]
                print(f"\n--- Sample {i+1} ---")
                print("Text:", item["text"])
                print("Answer:", item["answer"])
                if tag == 1:
                    print("Answer Content:", item["answer_content"])
                else:
                    print("Label Index:", item["answer_index"])
        except Exception as e:
            print(f"Error loading dataset {name}: {e}")
 

if __name__ == "__main__":
    datasets = ["mmlu", "medqa", "pubmedqa", "bioasq"]
    # print_samples(QADataset, datasets, 1)

    query = "A junior orthopaedic surgery resident is completing a carpal tunnel repair with the department chairman as the attending physician. During the case, the resident inadvertently cuts a flexor tendon. The tendon is repaired without complication. The attending tells the resident that the patient will do fine, and there is no need to report this minor complication that will not harm the patient, as he does not want to make the patient worry unnecessarily. He tells the resident to leave this complication out of the operative report. Which of the following is the correct next action for the resident to take?"

    filtered_triples = _Gen_Rev2_Triples(query)
    print(f"filtered_triples: {filtered_triples}")
