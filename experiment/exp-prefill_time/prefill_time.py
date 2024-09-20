# import argparse
# import datetime
# from utils.rag import RAG, GraphRAG, VectorRAG, HybridRAG
from utils.logger import Logger
# from data.rgb_info import (get_rgb_questions_answer, checkanswer)
# from data.multihop_info import (get_multihop_questions_answer,
#                                 multihop_checkanswer)
from utils.llm_env import (
    # OllamaEnv, EmbeddingEnv,
    VllmEnv)
# from utils.rag_env import GraphLLMEnv, VectorLLMEnv
# from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB
from transformers import AutoTokenizer


def encode(text, tokenizer, add_special_tokens=True):
    encode_text = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    return encode_text


def get_prompt_tokens(tokenizer, token_len, add_special_tokens=True):
    prompt_tokens = []
    idx = 0
    prompt = ''
    for triplet in all_triplets:
        if idx == len(token_len):
            break
        prompt += str(triplet)
        encode_text = encode(prompt + '\nTell me about Elon musk:\n',
                             tokenizer, add_special_tokens)
        if len(encode_text) >= token_len[idx]:
            prompt_tokens.append(encode_text[len(encode_text) -
                                             token_len[idx]:])
            idx += 1
    print('token_len:', [len(p) for p in prompt_tokens])
    return prompt_tokens


if __name__ == '__main__':

    db_name = 'rgb'
    graph_db = NebulaDB(db_name)

    ### get triplets
    entities = ['Elon musk']
    rel_map = graph_db.get_rel_map(entities=entities, depth=3, limit=1000000)
    clean_rel_map = graph_db.clean_rel_map(rel_map)
    knowledge_sequence = graph_db.get_knowledge_sequence(clean_rel_map)
    all_triplets = []
    for rel in knowledge_sequence:
        for triplet in graph_db.two_hop_parse_triplets(rel):
            all_triplets.append(triplet)
    all_triplets = [' '.join(triplet) for triplet in all_triplets]
    print(f"all_triplets: {len(all_triplets)}")

    ### vary prompt length
    # token_len = [128, 256, 512, 1024, 2048, 4096]
    token_len = [126, 254, 510, 1020, 2042, 4090]

    llama_tokenizer = AutoTokenizer.from_pretrained(
        '/home/hdd/model/LLama-2-13b-hf')
    llama_prompt_tokens = get_prompt_tokens(llama_tokenizer,
                                            token_len,
                                            add_special_tokens=True)

    yi_tokenizer = AutoTokenizer.from_pretrained(
        '/home/hdd/model/Yi-34B-Chat-8bits')
    yi_prompt_tokens = get_prompt_tokens(yi_tokenizer,
                                         token_len,
                                         add_special_tokens=False)

    ### evaluate prefill and generation time
    for llm_model_name in [
            'vllm_yi:34b_8bit', 'vllm_llama2:7b', 'vllm_llama2:13b'
    ]:
        generate_llm = VllmEnv(llm_model_name=llm_model_name,
                               tensor_parallel=1,
                               memory_utilization=0.8,
                               max_tokens=2)

        for i in range(3):
            generate_llm.complete('hello_world')

        logger = Logger(log_dir='./', log_name=f'{llm_model_name}.txt')
        generate_llm.set_logger(logger)

        prompt_tokens = yi_prompt_tokens if 'yi' in llm_model_name else llama_prompt_tokens
        for tokens in prompt_tokens:
            generate_llm.complete(prompt_token_ids=tokens)

        logger.save()
