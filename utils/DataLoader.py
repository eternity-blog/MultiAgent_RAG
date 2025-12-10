import os
import re
import json
from tqdm import tqdm

class QADataset:
    def __init__(self, data, dir="dataset/"):
        self.data = data.lower().split("_")[0]
        benchmark = json.load(open(os.path.join(dir, "benchmark.json")))
        if self.data not in benchmark:
            raise KeyError("{:s} not supported".format(data))
        
        self.dataset = benchmark[self.data]
        self.index = sorted(self.dataset.keys())

    def __process_data__(self, key):
        data = self.dataset[self.index[key]]
        question = data["question"]
        choices = [v for k, v in data["options"].items()]

        options = [" A: ", " B: ", " C: ", " D: "]

        text = question + "\n"
        for j in range(len(choices)):
            text += "{} {}\n".format(options[j], choices[j])

        answer = data["answer"].strip()
        label_index = ord(answer) - ord('A')
        answer_content = choices[label_index]

        return {"text": text, "answer": answer, "answer_index": label_index, "answer_content": answer_content}

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, key):
        if type(key) == int:
            return self.__process_data__(key)
        elif type(key) == slice:
            return [self.__getitem__(i) for i in range(self.__len__())[key]]
        else:
            raise KeyError("Key type not supported.")


class MedDDxLoader:
    def __init__(self, data, dir="dataset/"):
        benchmark = self.process_dataset(dir)
        self.data = data
        if self.data not in benchmark:
            raise KeyError("{:s} not supported".format(data))
        self.dataset = benchmark[self.data]
        self.index = sorted(self.dataset.keys())
    
    def process_dataset(self, dir):       

        benchmark = json.load(open(os.path.join(dir, "MedDDx.json")))
        
        data_dict = {'MedDDx':{}, 'MedDDx-Basic':{}, 'MedDDx-Intermediate':{}, 'MedDDx-Expert': {}}

        for idx, b in enumerate(benchmark):
            if b['sim_level_std'] > 0.04:
                data_dict['MedDDx-Basic'][idx] = b
            elif b['sim_level_std'] < 0.02:
                data_dict['MedDDx-Expert'][idx] = b
            else:
                data_dict['MedDDx-Intermediate'][idx] = b
            data_dict['MedDDx'][idx] = b
        
        return data_dict
        
    def __process_data__(self, key):
        data = self.dataset[self.index[key]]

        answer = data["answer"].strip()
        label_index = ord(answer) - ord('A')
        
        return {"text": data['query'], "answer": answer, "answer_index": label_index}

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, key):
        if type(key) == int:
            return self.__process_data__(key)
        elif type(key) == slice:
            return [self.__getitem__(i) for i in range(self.__len__())[key]]
        else:
            raise KeyError("Key type not supported.")