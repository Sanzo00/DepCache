# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
# from sklearn.model_selection import train_test_split

# from transformers.cache_utils import DynamicCache
# from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (
    # LlamaRotaryEmbedding, LlamaConfig,
    LlamaForCausalLM)
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    AutoModelForCausalLM,
    #   PreTrainedModel,
    GenerationConfig,
    # set_seed,
    # AutoConfig
)

import torch

# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
from data.rgb_info import get_rgb_questions_answer
from data.multihop_info import get_multihop_infer_questions_answer
from database.nebulagraph import NebulaDB
from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from utils import get_accuracy, checkanswer
from sklearn.model_selection import train_test_split


def load_llm(model_name):
    model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        # device_map=f"cuda:{device}",
        device_map="auto",
        attn_implementation="sdpa")
    # .cuda()
    # attn_implementation="flash_attention_2")
    
    model.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False)

    return model, tokenizer


def llm_generate(prompt, model: LlamaForCausalLM,
                 tokenizer: PreTrainedTokenizer):
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor(data=[input_ids], dtype=torch.int64).cuda()
    input_length = input_ids.size(-1)

    generation_config = GenerationConfig(do_sample=False,
                                         temperature=1.0,
                                         repetition_penalty=1.0,
                                         num_beams=1,
                                         eos_token_id=tokenizer.eos_token_id,
                                         max_new_tokens=1,    #测试TTFT
                                        #  tokenizer=tokenizer,
                                        #  stop_strings=[
                                        #      '<|im_end|>', "<|eot_id|>",
                                        #      "<|end_of_text|>", "<|endoftext|>"
                                        #  ]
                                         )
    
    import time
    generate_time = -time.time()
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        # tokenizer=tokenizer
    )
    generate_time += time.time()

    output_ids = outputs[0][input_length:]
    

    return input_ids, output_ids, generate_time



def retrieve(question,
             db: NebulaDB,
             entities_db: EntitiesDB,
             limit=10,
             depth=2,
             entnum=20):

    # retrieve_extract_entities
    q_embeddings = entities_db.get_embedding(question)
    ids, distances = entities_db.search(q_embeddings, limit=entnum)
    # print(f'question: {question}')
    # print(f'ids: {ids}')
    # print(f'distances: {distances}')
    similary_entities = [entities_db.id2entity[id] for id in ids]
    # print(f"similary_entities: {similary_entities}")
    entities = similary_entities

    print_text(f"question: {question}\n", color='red')
    print_text(f"entities: {entities}\n", color='red')

    all_rel_map = {}
    for entity in entities:
        rel_map = db.get_rel_map(entities=[entity], depth=depth, limit=limit)
        # print('graph query', entity, '\n', rel_map, '\n')
        all_rel_map.update(rel_map)
    clean_rel_map = db.clean_rel_map(all_rel_map)

    knowledge_sequences = []

    for k, v in clean_rel_map.items():
        # print(k, type(v))
        kg_seqs = db.get_knowledge_sequence({k: v})
        knowledge_sequences.append(kg_seqs)

    # print_text(f"knowledge_sequences: {len(knowledge_sequences)}\n",
    #             color='red')

    return knowledge_sequences

from tqdm import tqdm


llama_preamble = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nWrite a high-quality answer for the given question using only the following relevant search results.\n\n"

llama_query = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided search knowledge sequences (some of which might be irrelevant). If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|eot_id|><|start_header_id|>assistant<|end_header_id|>"

llama_query_norag = "<|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|eot_id|><|start_header_id|>assistant<|end_header_id|>"



# TODO: qwen instruct prompt template
# https://huggingface.co/Qwen/Qwen2.5-32B-Instruct

qwen_preamble = "<|im_start|>system\nWrite a high-quality answer for the given question using only the following relevant search results."

qwen_query = "<|im_end|>\n<|im_start|>user\nPlease write a high-quantify answer for the given question using only the provided search knowledge sequences (some of which might be irrelevant). If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|im_end|>\n<|im_start|>assistant\n"

qwen_query_norag = "<|im_start|>user\nPlease write a high-quantify answer for the given question. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|im_end|>\n<|im_start|>assistant\n"



def graphrag(dataset, model_name, entnum, limit, num=-1):

    if dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
    elif dataset == 'multihop':
        questions, answers = get_multihop_infer_questions_answer()
    else:
        raise NotImplementedError(f"dataset {dataset}")
    if num > 0:
        questions, answers =questions[:num], answers[:num]
    
    print(f"question: {len(questions)}, answer: {len(answers)}")

    if 'llama' in model_name.lower():
        preamble = llama_preamble
        query = llama_query
    elif 'qwen' in model_name.lower():
        preamble = qwen_preamble
        query = qwen_query
    else:
        raise NotImplementedError

    graph_db = NebulaDB(dataset)
    entities_db: EntitiesDB = EntitiesDB(db_name=f'{dataset}_entities',
                                         entities=graph_db.entities,
                                         overwrite=False)
    prompts = []
    for i, (question, answer) in enumerate(
            tqdm(zip(questions, answers), total=len(questions))):
        
        knowledge_sequences = retrieve(question,
                                       graph_db,
                                       entities_db,
                                       entnum=entnum,
                                       limit=limit)
        knowledge_sequences = [[seq + '\n' for seq in kg_seqs]
                               for kg_seqs in knowledge_sequences]

        knowledge_sequences_str = ''.join(
            [''.join(kg_seqs) for kg_seqs in knowledge_sequences])

        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        prompts.append(prompt)

    return prompts


def no_graphrag(dataset, num=-1):

    if dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
    elif dataset == 'multihop':
        questions, answers = get_multihop_infer_questions_answer()
    else:
        raise NotImplementedError(f"dataset {dataset}")
    
    if num > 0:
        questions, answers =questions[:num], answers[:num]
        
    print(f"question: {len(questions)}, answer: {len(answers)}")

    
    if 'llama' in model_name.lower():
        query = llama_query_norag
    elif 'qwen' in model_name.lower():
        query = qwen_query_norag
    else:
        raise NotImplementedError

    prompts = []
    for i, (question, answer) in enumerate(
            tqdm(zip(questions, answers), total=len(questions))):
        query_ = query.format(question=question)
        prompts.append(query_)

    return prompts


def generate_cost(prompts, log_file, model, tokenizer):
    data = []
    for prompt in prompts:
        
        input_ids, output_ids, generate_time = llm_generate(prompt=prompt,
                    model=model,
                    tokenizer=tokenizer)

        generate_text = tokenizer.decode(token_ids=output_ids.tolist())
        
        data.append({
            'prompt': prompt,
            'generate': generate_text,
            'input_length': input_ids.size(-1),
            'output_length': output_ids.size(-1),
            'generate_time': generate_time,
        })
        print('input_ids', input_ids.size(-1))
        print('output_ids', output_ids.size(-1))
        print('generate_time', generate_time)

    all_generate_time = [item['generate_time'] for item in data]
    all_input_length = [item['input_length'] for item in data]

    import numpy as np

    avg_time = np.average(all_generate_time[3:])
    avg_input_length = np.average(all_input_length)

    print("average generate time:", avg_time)
    print("average input length:", avg_input_length)
    data.append({
        "avg_generate_time": avg_time,
        "avg_input_length": avg_input_length,
    })

    save_to_json(log_file, data)



if __name__ == "__main__":


    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--model",
                        type=str,
                        default="/home/hdd/model/Meta-Llama-3-8B")
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--num', type=int, default=-1)
    parser.add_argument("--dataset", type=str, default="rgb")
    # parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=30,
                        help='number of triples retrieved for each entity')
    args = parser.parse_args()

    print(args)
    # torch.cuda.set_device(args.device)

    model, tokenizer = load_llm(args.model)
    model_name = args.model.split('/')[-1]
    from utils import create_dir
    create_dir('./log')
    from utils import file_exist, read_json, save_to_json
    from utils.base import get_date_now
    # data_file = f'./log/{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}_{get_date_now()}.json'
    # assert file_exist(data_file)
    # data = read_json(file_path=data_file)
    # print(f"load from {data_file}")

    # log_file = f'./cache/{args.dataset}/{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}.json'

    log_file = f'./log/graphrag_{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}_{get_date_now()}.json'
    graphrag_prompts = graphrag(args.dataset, model_name=model_name, entnum=args.ent, limit=args.limit, num=args.num)
    generate_cost(prompts=graphrag_prompts, log_file=log_file, model=model, tokenizer=tokenizer)

    log_file = f'./log/no_graphrag_{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}_{get_date_now()}.json'
    no_graphrag_prompts = no_graphrag(args.dataset, num=args.num)
    generate_cost(prompts=no_graphrag_prompts, log_file=log_file, model=model, tokenizer=tokenizer)







