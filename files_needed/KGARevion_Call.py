# KGARevion_Call.py
import os
import logging
import threading
from argparse import ArgumentParser, Namespace
from transformers import set_seed

from src.utils import BaseLLM
from action.generate import Generate
from action.review import Review
from action.answer import Answer

set_seed(42)
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class KGARevion(object):
    def __init__(self, args):
        super().__init__()
        self.agent_name = "KGARevion"
        self.role = (
            "You can answer questions by choosing Extract_Triplets and "
            "KnowledgeGraph_Classifier actions."
        )
        self.args = args

        print(f"⚡ [KGARevion] Initializing Models (LLM: {args.llm_name})... VRAM usage will increase.")

        # llm + pipeline
        self.llm = BaseLLM(args.llm_name)
        self.triplets_generator = Generate(self.llm, args)

        # review llm
        if getattr(args, "llm_name", None) == 'gpt-4-turbo':
            self.review_llm = BaseLLM('llama3.1')
        else:
            self.review_llm = self.llm

        self.classifier = Review(self.review_llm, args)

        # answer llm
        self.answer_generator = Answer(self.llm)

        print("✅ [KGARevion] Models Loaded Successfully.")
        

    def call(self, query):
        """
        输入:  query 文本
        输出:  filtered_triplets（三元组列表）
        """

        logging.info("Received query: %s", query)

        # --- 调用 triplets generator ---
        _res = self.triplets_generator.call(query)

        # print("DEBUG triplets_generator returned type:", type(_res))

        generated_triplets = None
        mt = None

        if isinstance(_res, (tuple, list)):
            try:
                for i, el in enumerate(_res[:3]):
                    print(f"DEBUG returned[{i}] type={type(el)}, repr={repr(el)[:400]}")
            except Exception:
                pass

            generated_triplets = _res[0] if len(_res) > 0 else None
            mt = _res[1] if len(_res) > 1 else None

        else:
            generated_triplets = _res
            mt = None

        #print(f"Generated Triplets: {generated_triplets}")

        # --- 过滤三元组 ---
        filtered_triplets, score = self.classifier.call(generated_triplets, query)

        #print("*@*" * 80)
        #print(f"Filtered Triplets: {filtered_triplets}")
        #print(type(filtered_triplets))
        #print("*@*" * 80)

        return filtered_triplets

    
    def call2(self, filtered_triplets, query):
        
        answer = self.answer_generator.call(filtered_triplets, query)
        return answer


# ------------------------
# Agent 缓存与线程安全控制
# ------------------------
_agent_cache = {}
_init_lock = threading.Lock()

def get_agent(llm_name="llama3.1", max_round=1, is_revise=True, kg_name='primeKG'):
    key = (llm_name, max_round, is_revise, kg_name)
    
    if key not in _agent_cache:
        with _init_lock:
            if key not in _agent_cache:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                weights_path = os.path.join(base_dir, "fine_tuned_model")
                
                args = Namespace(
                    dataset=None,
                    key=None,
                    type=None,
                    max_round=max_round,
                    is_revise=is_revise,
                    KG_name=kg_name,
                    llm_name=llm_name,
                    weights_path=weights_path
                )
                try:
                    _agent_cache[key] = KGARevion(args)
                except Exception as e:
                    logging.error(f"Failed to initialize KGARevion: {e}")
                    raise e
                    
    return _agent_cache[key]


def preload_kga_model():
    print("🚀 [System] Preloading KGARevion model into VRAM...")
    try:
        # 使用默认参数触发加载，这会将模型放入 _agent_cache
        get_agent() 
        return True
    except Exception as e:
        print(f"❌ [System] Preload failed: {e}")
        return False



def run_query(query, llm_name="llama3.1", max_round=1, is_revise=True, kg_name='primeKG'):
    agent = get_agent(llm_name=llm_name, max_round=max_round, is_revise=is_revise, kg_name=kg_name)
    return agent.call(query)


def Final_Gen(filtered_triplets, query, llm_name="llama3.1", max_round=1, is_revise=True, kg_name='primeKG'):
    agent = get_agent(llm_name=llm_name, max_round=max_round, is_revise=is_revise, kg_name=kg_name)
    return agent.call2(filtered_triplets, query)


if __name__ == '__main__':
    parser = ArgumentParser(description="Run a single query through KGARevion pipeline")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--llm_name", type=str, default="llama3.1")
    parser.add_argument("--max_round", type=int, default=1)
    parser.add_argument("--is_revise", action='store_true')
    parser.add_argument("--kg_name", type=str, default='primeKG')
    args = parser.parse_args()

    # 测试 run_query
    triplets = run_query(args.query, llm_name=args.llm_name, max_round=args.max_round, is_revise=args.is_revise, kg_name=args.kg_name)
    print(f"Filtered Triplets: {triplets}")

    # 测试 Final_Gen
    answer = Final_Gen(triplets, args.query, llm_name=args.llm_name, max_round=args.max_round, is_revise=args.is_revise, kg_name=args.kg_name)
    print(f"Answer: {answer}")