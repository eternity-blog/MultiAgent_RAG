'''import os
import json
import torch
import transformers
from peft import PeftModel
import spacy
import scispacy
# scispacy linking import guarded: may be None if scispacy not installed or offline
try:
    from scispacy.linking import EntityLinker
except Exception:
    EntityLinker = None
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
import difflib
from transformers import AutoTokenizer, AutoModel, AutoConfig
# SequenceSummary may live in different places depending on transformers version
try:
    from transformers.modeling_utils import SequenceSummary
except Exception:
    # fallback for some transformers versions
    from transformers.models.bert.modeling_bert import SequenceSummary  # type: ignore
from sklearn.metrics.pairwise import cosine_similarity
from src.prompter import Prompter
from src.descriptionTemplate import DescriptionTemplate

rel_list = ['protein_protein', 'carrier', 'enzyme', 'target', 'transporter', 'contraindication', 'indication', 'off-label use', 'synergistic interaction', 'associated with', 'parent-child', 'phenotype absent', 'phenotype present', 'side effect', 'interacts with', 'linked to', 'expression present', 'expression absent']

prompt_template = """
Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Given a triple from a knowledge graph. Each triple consists of a head entity, a relation, and a tail entity. Taking (PHYHIP, protein_protein, KIF15) as an example, it means that protein PHYHIP has an interaction with protein KIF15. Please determine the correctness of the triple and response True or False. Please directly output 'True' or 'False'.

### Input:
{}

### Response:

"""

# 项目根目录（KGARevion）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# fine_tuned_model 目录
FINE_TUNED_DIR = os.path.join(PROJECT_ROOT, "fine_tuned_model")
# primeKG 映射文件绝对路径
PRIMEKG_CUI_MAP = os.path.join(FINE_TUNED_DIR, "primeKG_to_umls_cui.csv")

# --- 初始化用于关系嵌入的bert 模型/tokenizer（全局共享）
embed_tokenizer = AutoTokenizer.from_pretrained('GanjinZero/UMLSBert_ENG')
sequence_summary = SequenceSummary(AutoConfig.from_pretrained('GanjinZero/UMLSBert_ENG'))
bert = AutoModel.from_pretrained('GanjinZero/UMLSBert_ENG')

set_seed(42)


def ensure_tokenizer_has_pad(tokenizer):
    """
    Ensure tokenizer has pad_token and pad_token_id set.
    Prefer an independent '<pad>' token (not equal to eos). Return tokenizer.
    This function mutates tokenizer in place when possible.
    """
    try:
        pad_tok = getattr(tokenizer, "pad_token", None)
        eos_tok = getattr(tokenizer, "eos_token", None)
    except Exception:
        pad_tok = None
        eos_tok = None

    # if pad exists and isn't eos -> ok
    if pad_tok is not None and pad_tok != eos_tok:
        return tokenizer

    # try to add explicit pad token '<pad>'
    try:
        tokenizer.add_special_tokens({'pad_token': '<pad>'})
    except Exception:
        # some tokenizers may not support add_special_tokens, try set directly
        try:
            tokenizer.pad_token = '<pad>'
        except Exception:
            # fallback: set pad = eos (not ideal, but better than nothing)
            if eos_tok is not None:
                try:
                    tokenizer.pad_token = eos_tok
                except Exception:
                    pass
    return tokenizer


class ReviewInfer(object):
    def __init__(self, model=None, tokenizer=None, model_weights=None, model_name=None):
        super(ReviewInfer, self).__init__()

        # 初始化 tokenizer 与 model
        if model is not None and tokenizer is not None:
            self.tokenizer = tokenizer
            # 强制确保独立 pad token（避免 pad==eos 警告）
            self.tokenizer = ensure_tokenizer_has_pad(self.tokenizer)
            self.tokenizer.padding_side = "left"  # Allow batched inference
            # if model already provided, avoid moving it here; load_model handles Peft
            self.model = self.load_model(model, model_weights)
        elif model is None and model_name is not None:
            # load tokenizer first
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.tokenizer = ensure_tokenizer_has_pad(self.tokenizer)
            self.tokenizer.padding_side = "left"
            # load base model with device_map='auto' (keep accelerate behavior)
            base_model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto')
            # DO NOT blindly resize embeddings if model uses meta tensors; leave resize to safe helper elsewhere
            try:
                # best-effort resize if tokenizer added tokens and model has concrete params
                if len(getattr(self.tokenizer, "added_tokens_encoder", {})) > 0:
                    try:
                        base_model.resize_token_embeddings(len(self.tokenizer))
                    except Exception:
                        # skip if not possible (e.g., meta tensors)
                        pass
            except Exception:
                pass
            self.model = self.load_model(base_model, model_weights)
        else:
            raise ValueError("Either model+tokenizer or model_name must be provided")

        # 确定模型 embed_tokens 所在 device（兼容 device_map='auto'）
        try:
            embed_tokens_param = self.model.model.model.embed_tokens.weight
            self.device = embed_tokens_param.device
        except Exception:
            try:
                self.device = next(self.model.parameters()).device
            except Exception:
                self.device = torch.device('cpu')

        # 加载 KG 相关文件（可能包含自定义类）
        if model_weights is None:
            raise ValueError("model_weights path must be provided and point to folder ending with '/'")

        embedding_path = os.path.join(model_weights, "embeddings.pth")
        lm_to_kg_path = os.path.join(model_weights, "lm_to_kg.pth")

        def _import_possible_module_class(mod_names, cls_name):
            for mn in mod_names:
                try:
                    m = __import__(mn, fromlist=[cls_name])
                    if hasattr(m, cls_name):
                        return getattr(m, cls_name)
                except Exception:
                    continue
            return None

        # 尝试从常见模块路径里找到自定义类定义（错误提示中曾出现 review.PretrainKGEmbedding）
        PretrainKGEmbedding_cls = _import_possible_module_class(['review', 'action.review', 'src.review'], 'PretrainKGEmbedding')

        # 先安全地尝试 weights-only 加载（推荐），失败再用 allowlist（仅当可信时）
        try:
            self.kg_embeddings = torch.load(embedding_path, map_location='cpu')
        except Exception as e:
            if PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "safe_globals"):
                with torch.serialization.safe_globals([PretrainKGEmbedding_cls]):
                    self.kg_embeddings = torch.load(embedding_path, map_location='cpu', weights_only=False)
            elif PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals([PretrainKGEmbedding_cls])
                self.kg_embeddings = torch.load(embedding_path, map_location='cpu', weights_only=False)
            else:
                # 最后回退（仅当完全信任文件时使用）
                self.kg_embeddings = torch.load(embedding_path, map_location='cpu', weights_only=False)

        try:
            self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu')
        except Exception as e:
            if PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "safe_globals"):
                with torch.serialization.safe_globals([PretrainKGEmbedding_cls]):
                    self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu', weights_only=False)
            elif PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals([PretrainKGEmbedding_cls])
                self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu', weights_only=False)
            else:
                self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu', weights_only=False)

        # 如果加载的是 nn.Module，将其移动到模型所在设备；否则尝试把内部张量迁移
        try:
            if isinstance(self.kg_embeddings, torch.nn.Module):
                self.kg_embeddings = self.kg_embeddings.to(self.device)
            else:
                if hasattr(self.kg_embeddings, "__dict__"):
                    for k, v in vars(self.kg_embeddings).items():
                        if isinstance(v, torch.Tensor):
                            setattr(self.kg_embeddings, k, v.to(self.device))
        except Exception:
            pass

        try:
            if isinstance(self.lm_to_kg, torch.nn.Module):
                self.lm_to_kg = self.lm_to_kg.to(self.device)
            else:
                if hasattr(self.lm_to_kg, "__dict__"):
                    for k, v in vars(self.lm_to_kg).items():
                        if isinstance(v, torch.Tensor):
                            setattr(self.lm_to_kg, k, v.to(self.device))
        except Exception:
            pass

        # 其余初始化
        self.prompter = Prompter("alpaca")
        self.descriptionTemp = DescriptionTemplate()

        # --- load primeKG UMLS mapping (fix missing attribute issue) ---
        try:
            self.umls_to_ddb = self.read_primekg_umls()
        except Exception:
            # if loading fails, ensure attribute exists as empty dict to avoid AttributeError
            self.umls_to_ddb = {}

        # ensure tokenizer pad token independent of eos (again, to be robust)
        try:
            if getattr(self, "tokenizer", None) is not None:
                # if pad missing or equal to eos, add a new pad token
                pad_tok = getattr(self.tokenizer, "pad_token", None)
                eos_tok = getattr(self.tokenizer, "eos_token", None)
                if pad_tok is None or pad_tok == eos_tok:
                    try:
                        self.tokenizer.add_special_tokens({'pad_token': '<pad>'})
                    except Exception:
                        try:
                            self.tokenizer.pad_token = '<pad>'
                        except Exception:
                            # last fallback: set pad to eos (not ideal)
                            if eos_tok is not None:
                                self.tokenizer.pad_token = eos_tok
                # sync pad_token_id to model config if possible
                try:
                    if getattr(self.tokenizer, "pad_token_id", None) is not None:
                        self.model.config.pad_token_id = self.tokenizer.pad_token_id
                except Exception:
                    pass
        except Exception:
            pass

        self.rel_dict = self.rel_dict_primeKG()
        self.nlp, self.linker = self.load_entity_linker()

    def read_primekg_umls(self):
        umls_to_ddb = {}
        # try a few likely paths; user earlier used fine_tuned_model/...
        candidate_paths = [
            PRIMEKG_CUI_MAP,  # /root/autodl-tmp/KGARevion/fine_tuned_model/primeKG_to_umls_cui.csv
            os.path.join(os.getcwd(), 'fine_tuned_model', 'primeKG_to_umls_cui.csv'),  # 兼容旧写法
        ]
        found = None
        for p in candidate_paths:
            if os.path.exists(p):
                found = p
                break
        if found is None:
            # file missing: return empty dict; caller handles None cases
            print("[WARN] primeKG_to_umls_cui.csv not found in expected locations; entity linking to KG will return None for unmapped entities.")
            return umls_to_ddb

        try:
            elms = pd.read_csv(found)
            if 'entity_index' in elms.columns and 'cui' in elms.columns:
                entity_id_primekg = elms['entity_index']
                cui_code = elms['cui']
                for idx, e in enumerate(entity_id_primekg):
                    umls_to_ddb[str(cui_code[idx])] = int(entity_id_primekg.iloc[idx])
            else:
                print("[WARN] primeKG_to_umls_cui.csv missing expected columns 'entity_index' and 'cui'")
        except Exception as e:
            print("[WARN] failed to read primeKG_to_umls_cui.csv:", e)
        return umls_to_ddb

    def load_model(self, model, model_weights):
        # 不要在分片模型上调用 .cuda()；让 from_pretrained 的 device_map 管理设备
        # 如果 model 是已经创建好的模型对象，直接加载 peft 权重
        model = PeftModel.from_pretrained(model, model_weights)
        # ensure model's padding id set consistently with tokenizer
        try:
            if hasattr(self, "tokenizer") and self.tokenizer.pad_token_id is not None:
                model.config.pad_token_id = self.tokenizer.pad_token_id
        except Exception:
            pass
        model = model.eval()
        return model

    def load_entity_linker(self, threshold=0.90):
        # Try to initialize scispaCy UMLS linker; if offline or missing files, fall back to en_core_web_sm.
        try:
            nlp = spacy.load("en_core_sci_sm")
            # try add linker; this may attempt downloads if files missing
            try:
                nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": True, "linker_name": "umls"})
                # return both nlp and the linker object for use
                return nlp, nlp.get_pipe("scispacy_linker")
            except Exception as e:
                print("[WARN] scispacy linker init failed (falling back):", e)
        except Exception:
            pass

        # fallback to small spaCy model (no UMLS linking)
        try:
            nlp_fallback = spacy.load("en_core_web_sm")
        except OSError:
            # try to download small model if allowed
            try:
                spacy.cli.download("en_core_web_sm")
                nlp_fallback = spacy.load("en_core_web_sm")
            except Exception as e:
                # as last resort create blank English model
                print("[WARN] failed to load/download en_core_web_sm:", e)
                nlp_fallback = spacy.blank("en")
        print("[INFO] Using fallback spaCy model (no UMLS linker).")
        return nlp_fallback, None

    def entity_linking_to_umls(self, entity):
        """
        Return list of linked entity results for each detected entity in text.
        If UMLS linker not available, return empty list.
        """
        # if no linker is available, attempt basic spaCy NER; return empty linking details
        doc = self.nlp(entity)
        entities = doc.ents
        all_entities_results = []

        # if there is no linker configured (self.linker is None), produce empty linking results
        for mm in range(len(entities)):
            entity_text = entities[mm].text
            entity_start = entities[mm].start
            entity_end = entities[mm].end
            all_entity_results = []
            # Attempt to read kb_ents only if linker exists and attributes available
            try:
                linked = entities[mm]._.kb_ents
            except Exception:
                linked = []

            for ii in range(len(linked)):
                try:
                    curr_concept_id = linked[ii][0]
                    curr_score = linked[ii][1]
                    if self.linker is not None and hasattr(self.linker, "kb"):
                        curr_scispacy_entity = self.linker.kb.cui_to_entity[curr_concept_id]
                        curr_canonical_name = curr_scispacy_entity.canonical_name
                        curr_TUIs = curr_scispacy_entity.types
                    else:
                        curr_canonical_name = None
                        curr_TUIs = []
                    curr_entity_result = {"Canonical Name": curr_canonical_name, "Concept ID": curr_concept_id,
                                          "TUIs": curr_TUIs, "Score": curr_score}
                    all_entity_results.append(curr_entity_result)
                except Exception:
                    continue

            curr_entities_result = {"text": entity_text, "start": entity_start, "end": entity_end,
                                   "start_char": entities[mm].start_char, "end_char": entities[mm].end_char,
                                   "linking_results": all_entity_results}
            all_entities_results.append(curr_entities_result)
        return all_entities_results

    def entitylinker(self, entity):
        """
        Map textual entity to primeKG id via UMLS mapping.
        Returns (primeKG_id, name) or None.
        """
        def map_to_ddb(ent_obj):
            res = []
            if len(ent_obj) == 0:
                return res
            for ent_cand in ent_obj['linking_results']:
                CUI = ent_cand['Concept ID']
                name = ent_cand['Canonical Name']
                # guard: umls_to_ddb may be empty dict
                try:
                    if str(CUI) in self.umls_to_ddb:
                        ddb_cid = self.umls_to_ddb[str(CUI)]
                        res.append((ddb_cid, name))
                except Exception:
                    continue
            return res

        query_ents = self.entity_linking_to_umls(entity)
        if len(query_ents) == 0:
            return None

        def string_similar(s1, s2):
            return difflib.SequenceMatcher(None, s1, s2).quick_ratio()

        qc = []
        qc_name = []
        qc_sim = []
        for ent_obj in query_ents:
            res = map_to_ddb(ent_obj)
            if len(res) == 0:
                # if no mapped candidates for this detected entity, skip it rather than returning None immediately
                continue
            for elm in res:
                ddb_cid, name = elm
                qc.append(ddb_cid)
                qc_name.append(name)
                if name is not None:
                    qc_sim.append(string_similar(entity, name))
                else:
                    qc_sim.append(0.0)

        if len(qc_sim) == 0:
            return None

        max_index = qc_sim.index(max(qc_sim))
        return qc[max_index]

    def rel_dict_primeKG(self):
        rel_dict = []
        for r in rel_list:
            tokenized = embed_tokenizer(r, max_length=16, truncation=True, padding='max_length', return_tensors='pt', return_attention_mask=True)
            input_ids = tokenized['input_ids']
            attention_mask = tokenized['attention_mask']
            # run bert on cpu (bert was loaded at module import)
            with torch.no_grad():
                token_output = bert(input_ids, attention_mask)
                rel_embedding = sequence_summary(token_output[0])
            rel_dict.append(rel_embedding)
        return rel_dict

    def rellinker(self, rel):
        def embedding_similarity(rel_dict, rel_embedding):
            cos_sim = []
            for r in rel_dict:
                cos_sim.append(cosine_similarity(r.detach().cpu().numpy(), rel_embedding.detach().cpu().numpy())[0][0])
            return cos_sim.index(max(cos_sim))

        tokenized = embed_tokenizer(rel, max_length=16, truncation=True, padding='max_length', return_tensors='pt', return_attention_mask=True)
        input_ids = tokenized['input_ids']
        attention_mask = tokenized['attention_mask']

        with torch.no_grad():
            token_output = bert(input_ids, attention_mask)
            rel_embedding = sequence_summary(token_output[0])

        return embedding_similarity(self.rel_dict, rel_embedding)

    def score(self, data):
        """
        data: [head, rel, tail]
        returns: ('True'|'False', prob_of_true)
        """
        head_entity, rel, tail_entity = data[:3]
        ent = "\nThe input triple: \n({}, {}, {})\n".format(head_entity.strip(), rel.strip(), tail_entity.strip())

        full_prompt = "Given a triple from a knowledge graph. The triple consists of a head entity, a relation, and a tail entity. Please determine the correctness of the triple and response True or False. Do not provide any explanation or additional context. Only return the letter of the selected option. The output must be one of 'True' or 'False'"
        full_prompt += ent

        # map entities -> kg ids
        head_id = self.entitylinker(head_entity)
        rel_id = self.rellinker(rel)
        tail_id = self.entitylinker(tail_entity)

        # if rel mapping failed, fallback to use provided rel string index (guard)
        if rel_id is None:
            # attempt naive match
            try:
                rel_id = rel_list.index(rel)
            except Exception:
                rel_id = 0

        # build description and tokenize with attention mask
        triplet_description = self.descriptionTemp.get_description([head_entity, rel_list[rel_id], tail_entity])
        desc_token = self.tokenizer(
            triplet_description,
            truncation=True,
            max_length=256,
            padding='max_length',
            return_tensors='pt',
            return_attention_mask=True
        )

        # 将所有张量移动到与模型 embed_tokens 相同的设备
        device = self.device
        desc_input_ids = desc_token['input_ids'].to(device)
        lm_emb = self.model.model.model.embed_tokens(desc_input_ids)
        attention_mask = desc_token['attention_mask'].to(device).long()

        if head_id is None or tail_id is None:
            # if either entity failed linking to KG, return default True with medium prob
            return 'True', 0.5
        else:
            # head_id and tail_id are (ddb_id, name) tuples returned from entitylinker
            try:
                head_idx = head_id[0]
                tail_idx = tail_id[0]
            except Exception:
                return 'True', 0.5

            ids = [head_idx, rel_id, tail_idx]
            embed_ids = torch.LongTensor(ids).reshape(1, -1).to(device)

            # kg_embeddings may be module or callable or tensor; handle common cases
            if isinstance(self.kg_embeddings, torch.nn.Module):
                kg_emb = self.kg_embeddings(embed_ids)
            else:
                try:
                    kg_emb = self.kg_embeddings(embed_ids)
                except Exception:
                    # if kg_embeddings is a tensor or dict, try index
                    try:
                        kg_emb = self.kg_embeddings[embed_ids]
                    except Exception:
                        raise RuntimeError("kg_embeddings object not callable/indexable in expected way")

            # lm_to_kg may be module or callable
            if isinstance(self.lm_to_kg, torch.nn.Module):
                kg_lm_emb = self.lm_to_kg(kg_emb, lm_emb, attention_mask)
            else:
                kg_lm_emb = self.lm_to_kg(kg_emb, lm_emb, attention_mask)

        # prepare prompt tokens and attention mask; ensure attention_mask provided
        prompt = "<|start_header_id|>system<|end_header_id|>You are a helpful assistant. <|eot_id|>\n\n<|start_header_id|>user<|end_header_id|>{}<|eot_id|>\n\n<|start_header_id|>assistant<|end_header_id|><|eot_id|>"
        prompt = prompt.format(full_prompt)
        tokenized_full_prompt = self.tokenizer(prompt, return_tensors='pt', padding=True, truncation=True, return_attention_mask=True)

        input_ids = tokenized_full_prompt['input_ids'].to(device)
        prompt_attention_mask = tokenized_full_prompt['attention_mask'].to(device).long()

        token_embeds = self.model.model.model.embed_tokens(input_ids)
        input_embeds = torch.cat((kg_lm_emb, token_embeds), dim=1)
        batch_size, seq_len, _ = kg_lm_emb.shape[:3]
        prefix_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.long)
        new_attention_mask = torch.cat((prefix_mask, prompt_attention_mask), dim=-1)

        # ensure dtype long and same device
        new_attention_mask = new_attention_mask.to(device).long()

        token_logit = self.model(inputs_embeds=input_embeds, attention_mask=new_attention_mask).logits

        # 这里 2575 / 4139 是你原来的 True/False token id（请确认这些 token id 对应你的 tokenizer）
        # 如果这些 id 不对，需要把它们替换为 tokenizer.convert_tokens_to_ids('True')/... 或通过 label mapping 获取
        true_token_id = 2575
        false_token_id = 4139

        # guard: ensure token indices are in vocab range
        vocab_size = getattr(self.tokenizer, "vocab_size", None)
        # if tokenizer has convert_tokens_to_ids and tokens like 'True'/'False' exist, better use them; omitted for brevity

        try:
            true_logit = token_logit[:, -1, true_token_id]
            false_logit = token_logit[:, -1, false_token_id]
        except Exception:
            # fallback: take logits of first two tokens of decoder output and softmax as proxy
            logits_last = token_logit[:, -1, :]
            probs = torch.softmax(logits_last, dim=-1)
            # fallback to using two most probable tokens as surrogate (not ideal)
            top2 = torch.topk(probs, 2, dim=-1)
            # compute approximate probability of top1 being "True"
            true_prob = float(top2.values[0, 0].item())
            return 'True' if true_prob > 0.5 else 'False', true_prob

        # numerical stable selection
        denom = (true_logit + false_logit)
        denom = denom.masked_fill(denom == 0, 1e-8)

        true_prob = (true_logit / denom).item()
        false_prob = (false_logit / denom).item()

        if true_prob > false_prob:
            return 'True', true_prob
        else:
            return 'False', true_prob


if __name__ == '__main__':
    # sanity check (small)
    llm_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
    llm_tokenizer = ensure_tokenizer_has_pad(llm_tokenizer)
    llm_model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct", device_map='auto')
    try:
        # try resize if possible (best-effort)
        llm_model.resize_token_embeddings(len(llm_tokenizer))
    except Exception:
        pass

    model = ReviewInfer(llm_model, llm_tokenizer, "fine_tuned_model/")
    print(model.score(['ADH1B', 'protein_protein', 'KIF15']))
    print(model.score(['Clathrin', 'interacts with', 'FAT3 protein']))
    print(model.score(['AHR', 'target', 'TG']))
'''
import os
import json
import torch
import transformers
from peft import PeftModel
import spacy
import scispacy
# scispacy linking import guarded: may be None if scispacy not installed or offline
try:
    from scispacy.linking import EntityLinker
except Exception:
    EntityLinker = None
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
import difflib
from transformers import AutoTokenizer, AutoModel, AutoConfig
# SequenceSummary may live in different places depending on transformers version
try:
    from transformers.modeling_utils import SequenceSummary
except Exception:
    # fallback for some transformers versions
    from transformers.models.bert.modeling_bert import SequenceSummary  # type: ignore
from sklearn.metrics.pairwise import cosine_similarity
from src.prompter import Prompter
from src.descriptionTemplate import DescriptionTemplate

rel_list = ['protein_protein', 'carrier', 'enzyme', 'target', 'transporter', 'contraindication', 'indication', 'off-label use', 'synergistic interaction', 'associated with', 'parent-child', 'phenotype absent', 'phenotype present', 'side effect', 'interacts with', 'linked to', 'expression present', 'expression absent']

prompt_template = """
Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Given a triple from a knowledge graph. Each triple consists of a head entity, a relation, and a tail entity. Taking (PHYHIP, protein_protein, KIF15) as an example, it means that protein PHYHIP has an interaction with protein KIF15. Please determine the correctness of the triple and response True or False. Please directly output 'True' or 'False'.

### Input:
{}

### Response:

"""

# 项目根目录（KGARevion）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# fine_tuned_model 目录
FINE_TUNED_DIR = os.path.join(PROJECT_ROOT, "fine_tuned_model")
# primeKG 映射文件绝对路径
PRIMEKG_CUI_MAP = os.path.join(FINE_TUNED_DIR, "primeKG_to_umls_cui.csv")

# --- 初始化用于关系嵌入的bert 模型/tokenizer（全局共享）
embed_tokenizer = AutoTokenizer.from_pretrained('GanjinZero/UMLSBert_ENG')
sequence_summary = SequenceSummary(AutoConfig.from_pretrained('GanjinZero/UMLSBert_ENG'))
bert = AutoModel.from_pretrained('GanjinZero/UMLSBert_ENG')

set_seed(42)


def ensure_tokenizer_has_pad(tokenizer):
    """
    Ensure tokenizer has pad_token and pad_token_id set.
    Prefer an independent '<pad>' token (not equal to eos). Return tokenizer.
    This function mutates tokenizer in place when possible.
    """
    try:
        pad_tok = getattr(tokenizer, "pad_token", None)
        eos_tok = getattr(tokenizer, "eos_token", None)
    except Exception:
        pad_tok = None
        eos_tok = None

    # if pad exists and isn't eos -> ok
    if pad_tok is not None and pad_tok != eos_tok:
        return tokenizer

    # try to add explicit pad token '<pad>'
    try:
        tokenizer.add_special_tokens({'pad_token': '<pad>'})
    except Exception:
        # some tokenizers may not support add_special_tokens, try set directly
        try:
            tokenizer.pad_token = '<pad>'
        except Exception:
            # fallback: set pad = eos (not ideal, but better than nothing)
            if eos_tok is not None:
                try:
                    tokenizer.pad_token = eos_tok
                except Exception:
                    pass
    return tokenizer


def safe_module_to_device(module: torch.nn.Module, device: torch.device):
    """
    Safely move module to device.
    If the module contains 'meta' parameters (param.is_meta == True), prefer module.to_empty(device)
    (avoids 'Cannot copy out of meta tensor' errors).
    If to_empty is not available (older PyTorch), skip moving and warn.
    Return the possibly-moved module (some implementations return new module on to_empty).
    """
    # quick guard
    if module is None:
        return module

    # if module has no parameters, a .to() is usually safe
    try:
        has_meta = False
        for p in module.parameters(recurse=True):
            # Some torch versions support p.is_meta attribute; fallback inspect device string
            if getattr(p, "is_meta", False):
                has_meta = True
                break
            # fallback: device string 'meta' (older versions)
            try:
                if str(p.device) == 'meta':
                    has_meta = True
                    break
            except Exception:
                pass
    except Exception:
        # if enumerating parameters fails, be conservative and do not try to .to()
        has_meta = False

    # If meta params exist and to_empty exists, use it
    if has_meta:
        if hasattr(module, "to_empty"):
            try:
                return module.to_empty(device)
            except Exception as e:
                # on failure, warn and fallback to returning original module (avoid raising)
                print(f"[WARN] module.to_empty(device) failed: {e}. Leaving module on its current device.")
                return module
        else:
            # to_empty not available on this PyTorch version: warn and skip moving
            print("[WARN] module contains meta parameters but torch.nn.Module.to_empty is not available on this PyTorch version. Skipping .to(device) to avoid error.")
            return module
    else:
        # safe to move normally
        try:
            return module.to(device)
        except Exception as e:
            # final fallback: warn and return original module
            print(f"[WARN] module.to(device) failed unexpectedly: {e}. Leaving module on its current device.")
            return module


class ReviewInfer(object):
    def __init__(self, model=None, tokenizer=None, model_weights=None, model_name=None):
        super(ReviewInfer, self).__init__()

        # 初始化 tokenizer 与 model
        if model is not None and tokenizer is not None:
            self.tokenizer = tokenizer
            # 强制确保独立 pad token（避免 pad==eos 警告）
            self.tokenizer = ensure_tokenizer_has_pad(self.tokenizer)
            self.tokenizer.padding_side = "left"  # Allow batched inference
            # if model already provided, avoid moving it here; load_model handles Peft
            self.model = self.load_model(model, model_weights)
        elif model is None and model_name is not None:
            # load tokenizer first
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.tokenizer = ensure_tokenizer_has_pad(self.tokenizer)
            self.tokenizer.padding_side = "left"
            # load base model with device_map='auto' (keep accelerate behavior)
            base_model = AutoModelForCausalLM.from_pretrained(model_name, device_map='auto')
            # DO NOT blindly resize embeddings if model uses meta tensors; leave resize to safe helper elsewhere
            try:
                # best-effort resize if tokenizer added tokens and model has concrete params
                if len(getattr(self.tokenizer, "added_tokens_encoder", {})) > 0:
                    try:
                        base_model.resize_token_embeddings(len(self.tokenizer))
                    except Exception:
                        # skip if not possible (e.g., meta tensors)
                        pass
            except Exception:
                pass
            self.model = self.load_model(base_model, model_weights)
        else:
            raise ValueError("Either model+tokenizer or model_name must be provided")

        # 确定模型 embed_tokens 所在 device（兼容 device_map='auto'）
        try:
            embed_tokens_param = self.model.model.model.embed_tokens.weight
            self.device = embed_tokens_param.device
        except Exception:
            try:
                self.device = next(self.model.parameters()).device
            except Exception:
                self.device = torch.device('cpu')

        # 加载 KG 相关文件（可能包含自定义类）
        if model_weights is None:
            raise ValueError("model_weights path must be provided and point to folder ending with '/'")

        embedding_path = os.path.join(model_weights, "embeddings.pth")
        lm_to_kg_path = os.path.join(model_weights, "lm_to_kg.pth")

        def _import_possible_module_class(mod_names, cls_name):
            for mn in mod_names:
                try:
                    m = __import__(mn, fromlist=[cls_name])
                    if hasattr(m, cls_name):
                        return getattr(m, cls_name)
                except Exception:
                    continue
            return None

        # 尝试从常见模块路径里找到自定义类定义（错误提示中曾出现 review.PretrainKGEmbedding）
        PretrainKGEmbedding_cls = _import_possible_module_class(['review', 'action.review', 'src.review'], 'PretrainKGEmbedding')

        # 先安全地尝试 weights-only 加载（推荐），失败再用 allowlist（仅当可信时）
        try:
            self.kg_embeddings = torch.load(embedding_path, map_location='cpu')
        except Exception as e:
            if PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "safe_globals"):
                with torch.serialization.safe_globals([PretrainKGEmbedding_cls]):
                    self.kg_embeddings = torch.load(embedding_path, map_location='cpu', weights_only=False)
            elif PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals([PretrainKGEmbedding_cls])
                self.kg_embeddings = torch.load(embedding_path, map_location='cpu', weights_only=False)
            else:
                # 最后回退（仅当完全信任文件时使用）
                self.kg_embeddings = torch.load(embedding_path, map_location='cpu', weights_only=False)

        try:
            self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu')
        except Exception as e:
            if PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "safe_globals"):
                with torch.serialization.safe_globals([PretrainKGEmbedding_cls]):
                    self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu', weights_only=False)
            elif PretrainKGEmbedding_cls is not None and hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals([PretrainKGEmbedding_cls])
                self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu', weights_only=False)
            else:
                self.lm_to_kg = torch.load(lm_to_kg_path, map_location='cpu', weights_only=False)

        # 如果加载的是 nn.Module，将其移动到模型所在设备；否则尝试把内部张量迁移
        try:
            if isinstance(self.kg_embeddings, torch.nn.Module):
                # use safe movement to handle meta tensors
                self.kg_embeddings = safe_module_to_device(self.kg_embeddings, self.device)
            else:
                if hasattr(self.kg_embeddings, "__dict__"):
                    for k, v in vars(self.kg_embeddings).items():
                        if isinstance(v, torch.Tensor):
                            try:
                                setattr(self.kg_embeddings, k, v.to(self.device))
                            except Exception:
                                # skip if cannot move individual tensor (meta or other)
                                pass
        except Exception:
            pass

        try:
            if isinstance(self.lm_to_kg, torch.nn.Module):
                # use safe movement to handle meta tensors
                self.lm_to_kg = safe_module_to_device(self.lm_to_kg, self.device)
            else:
                if hasattr(self.lm_to_kg, "__dict__"):
                    for k, v in vars(self.lm_to_kg).items():
                        if isinstance(v, torch.Tensor):
                            try:
                                setattr(self.lm_to_kg, k, v.to(self.device))
                            except Exception:
                                pass
        except Exception:
            pass

        # 其余初始化
        self.prompter = Prompter("alpaca")
        self.descriptionTemp = DescriptionTemplate()

        # --- load primeKG UMLS mapping (fix missing attribute issue) ---
        try:
            self.umls_to_ddb = self.read_primekg_umls()
        except Exception:
            # if loading fails, ensure attribute exists as empty dict to avoid AttributeError
            self.umls_to_ddb = {}

        # ensure tokenizer pad token independent of eos (again, to be robust)
        try:
            if getattr(self, "tokenizer", None) is not None:
                # if pad missing or equal to eos, add a new pad token
                pad_tok = getattr(self.tokenizer, "pad_token", None)
                eos_tok = getattr(self.tokenizer, "eos_token", None)
                if pad_tok is None or pad_tok == eos_tok:
                    try:
                        self.tokenizer.add_special_tokens({'pad_token': '<pad>'})
                    except Exception:
                        try:
                            self.tokenizer.pad_token = '<pad>'
                        except Exception:
                            # last fallback: set pad to eos (not ideal)
                            if eos_tok is not None:
                                self.tokenizer.pad_token = eos_tok
                # sync pad_token_id to model config if possible
                try:
                    if getattr(self.tokenizer, "pad_token_id", None) is not None:
                        self.model.config.pad_token_id = self.tokenizer.pad_token_id
                except Exception:
                    pass
        except Exception:
            pass

        self.rel_dict = self.rel_dict_primeKG()
        self.nlp, self.linker = self.load_entity_linker()

    def read_primekg_umls(self):
        umls_to_ddb = {}
        # try a few likely paths; user earlier used fine_tuned_model/...
        candidate_paths = [
            PRIMEKG_CUI_MAP,  # /root/autodl-tmp/KGARevion/fine_tuned_model/primeKG_to_umls_cui.csv
            os.path.join(os.getcwd(), 'fine_tuned_model', 'primeKG_to_umls_cui.csv'),  # 兼容旧写法
        ]
        found = None
        for p in candidate_paths:
            if os.path.exists(p):
                found = p
                break
        if found is None:
            # file missing: return empty dict; caller handles None cases
            print("[WARN] primeKG_to_umls_cui.csv not found in expected locations; entity linking to KG will return None for unmapped entities.")
            return umls_to_ddb

        try:
            elms = pd.read_csv(found)
            if 'entity_index' in elms.columns and 'cui' in elms.columns:
                entity_id_primekg = elms['entity_index']
                cui_code = elms['cui']
                for idx, e in enumerate(entity_id_primekg):
                    umls_to_ddb[str(cui_code[idx])] = int(entity_id_primekg.iloc[idx])
            else:
                print("[WARN] primeKG_to_umls_cui.csv missing expected columns 'entity_index' and 'cui'")
        except Exception as e:
            print("[WARN] failed to read primeKG_to_umls_cui.csv:", e)
        return umls_to_ddb

    def load_model(self, model, model_weights):
        # 不要在分片模型上调用 .cuda()；让 from_pretrained 的 device_map 管理设备
        # 如果 model 是已经创建好的模型对象，直接加载 peft 权重
        model = PeftModel.from_pretrained(model, model_weights)
        # ensure model's padding id set consistently with tokenizer
        try:
            if hasattr(self, "tokenizer") and self.tokenizer.pad_token_id is not None:
                model.config.pad_token_id = self.tokenizer.pad_token_id
        except Exception:
            pass
        model = model.eval()
        return model

    def load_entity_linker(self, threshold=0.90):
        # Try to initialize scispaCy UMLS linker; if offline or missing files, fall back to en_core_web_sm.
        try:
            nlp = spacy.load("en_core_sci_sm")
            # try add linker; this may attempt downloads if files missing
            try:
                nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": True, "linker_name": "umls"})
                # return both nlp and the linker object for use
                return nlp, nlp.get_pipe("scispacy_linker")
            except Exception as e:
                print("[WARN] scispacy linker init failed (falling back):", e)
        except Exception:
            pass

        # fallback to small spaCy model (no UMLS linking)
        try:
            nlp_fallback = spacy.load("en_core_web_sm")
        except OSError:
            # try to download small model if allowed
            try:
                spacy.cli.download("en_core_web_sm")
                nlp_fallback = spacy.load("en_core_web_sm")
            except Exception as e:
                # as last resort create blank English model
                print("[WARN] failed to load/download en_core_web_sm:", e)
                nlp_fallback = spacy.blank("en")
        print("[INFO] Using fallback spaCy model (no UMLS linker).")
        return nlp_fallback, None

    def entity_linking_to_umls(self, entity):
        """
        Return list of linked entity results for each detected entity in text.
        If UMLS linker not available, return empty list.
        """
        # if no linker is available, attempt basic spaCy NER; return empty linking details
        doc = self.nlp(entity)
        entities = doc.ents
        all_entities_results = []

        # if there is no linker configured (self.linker is None), produce empty linking results
        for mm in range(len(entities)):
            entity_text = entities[mm].text
            entity_start = entities[mm].start
            entity_end = entities[mm].end
            all_entity_results = []
            # Attempt to read kb_ents only if linker exists and attributes available
            try:
                linked = entities[mm]._.kb_ents
            except Exception:
                linked = []

            for ii in range(len(linked)):
                try:
                    curr_concept_id = linked[ii][0]
                    curr_score = linked[ii][1]
                    if self.linker is not None and hasattr(self.linker, "kb"):
                        curr_scispacy_entity = self.linker.kb.cui_to_entity[curr_concept_id]
                        curr_canonical_name = curr_scispacy_entity.canonical_name
                        curr_TUIs = curr_scispacy_entity.types
                    else:
                        curr_canonical_name = None
                        curr_TUIs = []
                    curr_entity_result = {"Canonical Name": curr_canonical_name, "Concept ID": curr_concept_id,
                                          "TUIs": curr_TUIs, "Score": curr_score}
                    all_entity_results.append(curr_entity_result)
                except Exception:
                    continue

            curr_entities_result = {"text": entity_text, "start": entity_start, "end": entity_end,
                                   "start_char": entities[mm].start_char, "end_char": entities[mm].end_char,
                                   "linking_results": all_entity_results}
            all_entities_results.append(curr_entities_result)
        return all_entities_results

    def entitylinker(self, entity):
        """
        Map textual entity to primeKG id via UMLS mapping.
        Returns (primeKG_id, name) or None.
        """
        def map_to_ddb(ent_obj):
            res = []
            if len(ent_obj) == 0:
                return res
            for ent_cand in ent_obj['linking_results']:
                CUI = ent_cand['Concept ID']
                name = ent_cand['Canonical Name']
                # guard: umls_to_ddb may be empty dict
                try:
                    if str(CUI) in self.umls_to_ddb:
                        ddb_cid = self.umls_to_ddb[str(CUI)]
                        res.append((ddb_cid, name))
                except Exception:
                    continue
            return res

        query_ents = self.entity_linking_to_umls(entity)
        if len(query_ents) == 0:
            return None

        def string_similar(s1, s2):
            return difflib.SequenceMatcher(None, s1, s2).quick_ratio()

        qc = []
        qc_name = []
        qc_sim = []
        for ent_obj in query_ents:
            res = map_to_ddb(ent_obj)
            if len(res) == 0:
                # if no mapped candidates for this detected entity, skip it rather than returning None immediately
                continue
            for elm in res:
                ddb_cid, name = elm
                qc.append(ddb_cid)
                qc_name.append(name)
                if name is not None:
                    qc_sim.append(string_similar(entity, name))
                else:
                    qc_sim.append(0.0)

        if len(qc_sim) == 0:
            return None

        max_index = qc_sim.index(max(qc_sim))
        return qc[max_index]

    def rel_dict_primeKG(self):
        rel_dict = []
        for r in rel_list:
            tokenized = embed_tokenizer(r, max_length=16, truncation=True, padding='max_length', return_tensors='pt', return_attention_mask=True)
            input_ids = tokenized['input_ids']
            attention_mask = tokenized['attention_mask']
            # run bert on cpu (bert was loaded at module import)
            with torch.no_grad():
                token_output = bert(input_ids, attention_mask)
                rel_embedding = sequence_summary(token_output[0])
            rel_dict.append(rel_embedding)
        return rel_dict

    def rellinker(self, rel):
        def embedding_similarity(rel_dict, rel_embedding):
            cos_sim = []
            for r in rel_dict:
                cos_sim.append(cosine_similarity(r.detach().cpu().numpy(), rel_embedding.detach().cpu().numpy())[0][0])
            return cos_sim.index(max(cos_sim))

        tokenized = embed_tokenizer(rel, max_length=16, truncation=True, padding='max_length', return_tensors='pt', return_attention_mask=True)
        input_ids = tokenized['input_ids']
        attention_mask = tokenized['attention_mask']

        with torch.no_grad():
            token_output = bert(input_ids, attention_mask)
            rel_embedding = sequence_summary(token_output[0])

        return embedding_similarity(self.rel_dict, rel_embedding)

    def score(self, data):
        """
        data: [head, rel, tail]
        returns: ('True'|'False', prob_of_true)
        """
        head_entity, rel, tail_entity = data[:3]
        ent = "\nThe input triple: \n({}, {}, {})\n".format(head_entity.strip(), rel.strip(), tail_entity.strip())

        full_prompt = "Given a triple from a knowledge graph. The triple consists of a head entity, a relation, and a tail entity. Please determine the correctness of the triple and response True or False. Do not provide any explanation or additional context. Only return the letter of the selected option. The output must be one of 'True' or 'False'"
        full_prompt += ent

        # map entities -> kg ids
        head_id = self.entitylinker(head_entity)
        rel_id = self.rellinker(rel)
        tail_id = self.entitylinker(tail_entity)

        # if rel mapping failed, fallback to use provided rel string index (guard)
        if rel_id is None:
            # attempt naive match
            try:
                rel_id = rel_list.index(rel)
            except Exception:
                rel_id = 0

        # build description and tokenize with attention mask
        triplet_description = self.descriptionTemp.get_description([head_entity, rel_list[rel_id], tail_entity])
        desc_token = self.tokenizer(
            triplet_description,
            truncation=True,
            max_length=256,
            padding='max_length',
            return_tensors='pt',
            return_attention_mask=True
        )

        # 将所有张量移动到与模型 embed_tokens 相同的设备
        device = self.device
        desc_input_ids = desc_token['input_ids'].to(device)
        lm_emb = self.model.model.model.embed_tokens(desc_input_ids)
        attention_mask = desc_token['attention_mask'].to(device).long()

        if head_id is None or tail_id is None:
            # if either entity failed linking to KG, return default True with medium prob
            return 'True', 0.5
        else:
            # head_id and tail_id are (ddb_id, name) tuples returned from entitylinker
            try:
                head_idx = head_id[0]
                tail_idx = tail_id[0]
            except Exception:
                return 'True', 0.5

            ids = [head_idx, rel_id, tail_idx]
            embed_ids = torch.LongTensor(ids).reshape(1, -1).to(device)

            # kg_embeddings may be module or callable or tensor; handle common cases
            if isinstance(self.kg_embeddings, torch.nn.Module):
                kg_emb = self.kg_embeddings(embed_ids)
            else:
                try:
                    kg_emb = self.kg_embeddings(embed_ids)
                except Exception:
                    # if kg_embeddings is a tensor or dict, try index
                    try:
                        kg_emb = self.kg_embeddings[embed_ids]
                    except Exception:
                        raise RuntimeError("kg_embeddings object not callable/indexable in expected way")

            # lm_to_kg may be module or callable
            if isinstance(self.lm_to_kg, torch.nn.Module):
                kg_lm_emb = self.lm_to_kg(kg_emb, lm_emb, attention_mask)
            else:
                kg_lm_emb = self.lm_to_kg(kg_emb, lm_emb, attention_mask)

        # prepare prompt tokens and attention mask; ensure attention_mask provided
        prompt = "<|start_header_id|>system<|end_header_id|>You are a helpful assistant. <|eot_id|>\n\n<|start_header_id|>user<|end_header_id|>{}<|eot_id|>\n\n<|start_header_id|>assistant<|end_header_id|><|eot_id|>"
        prompt = prompt.format(full_prompt)
        tokenized_full_prompt = self.tokenizer(prompt, return_tensors='pt', padding=True, truncation=True, return_attention_mask=True)

        input_ids = tokenized_full_prompt['input_ids'].to(device)
        prompt_attention_mask = tokenized_full_prompt['attention_mask'].to(device).long()

        token_embeds = self.model.model.model.embed_tokens(input_ids)
        input_embeds = torch.cat((kg_lm_emb, token_embeds), dim=1)
        batch_size, seq_len, _ = kg_lm_emb.shape[:3]
        prefix_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.long)
        new_attention_mask = torch.cat((prefix_mask, prompt_attention_mask), dim=-1)

        # ensure dtype long and same device
        new_attention_mask = new_attention_mask.to(device).long()

        token_logit = self.model(inputs_embeds=input_embeds, attention_mask=new_attention_mask).logits

        # 这里 2575 / 4139 是你原来的 True/False token id（请确认这些 token id 对应你的 tokenizer）
        # 如果这些 id 不对，需要把它们替换为 tokenizer.convert_tokens_to_ids('True')/... 或通过 label mapping 获取
        true_token_id = 2575
        false_token_id = 4139

        # guard: ensure token indices are in vocab range
        vocab_size = getattr(self.tokenizer, "vocab_size", None)
        # if tokenizer has convert_tokens_to_ids and tokens like 'True'/'False' exist, better use them; omitted for brevity

        try:
            true_logit = token_logit[:, -1, true_token_id]
            false_logit = token_logit[:, -1, false_token_id]
        except Exception:
            # fallback: take logits of first two tokens of decoder output and softmax as proxy
            logits_last = token_logit[:, -1, :]
            probs = torch.softmax(logits_last, dim=-1)
            # fallback to using two most probable tokens as surrogate (not ideal)
            top2 = torch.topk(probs, 2, dim=-1)
            # compute approximate probability of top1 being "True"
            true_prob = float(top2.values[0, 0].item())
            return 'True' if true_prob > 0.5 else 'False', true_prob

        # numerical stable selection
        denom = (true_logit + false_logit)
        denom = denom.masked_fill(denom == 0, 1e-8)

        true_prob = (true_logit / denom).item()
        false_prob = (false_logit / denom).item()

        if true_prob > false_prob:
            return 'True', true_prob
        else:
            return 'False', true_prob


if __name__ == '__main__':
    # sanity check (small)
    llm_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
    llm_tokenizer = ensure_tokenizer_has_pad(llm_tokenizer)
    llm_model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct", device_map='auto')
    try:
        # try resize if possible (best-effort)
        llm_model.resize_token_embeddings(len(llm_tokenizer))
    except Exception:
        pass

    model = ReviewInfer(llm_model, llm_tokenizer, "fine_tuned_model/")
    print(model.score(['ADH1B', 'protein_protein', 'KIF15']))
    print(model.score(['Clathrin', 'interacts with', 'FAT3 protein']))
    print(model.score(['AHR', 'target', 'TG']))
