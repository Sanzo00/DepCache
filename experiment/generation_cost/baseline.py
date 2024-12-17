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


def load_llm(model_name, flag):
    if flag == False:
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        # device_map=f"cuda:{device}",
        attn_implementation="sdpa").cuda()
    else:
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        # device_map=f"cuda:{device}",
        device_map="auto",
        attn_implementation="sdpa")
    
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
                                         temperature=0,
                                         repetition_penalty=1.0,
                                         num_beams=1,
                                         eos_token_id=tokenizer.eos_token_id,
                                         max_new_tokens=1, #测试TTFT
                                         stop_strings=[
                                             '<|im_end|>', "<|eot_id|>",
                                             "<|end_of_text|>", "<|endoftext|>"
                                         ])
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        tokenizer=tokenizer
    )

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist()), input_length

from utils import get_accuracy, checkanswer

import sys
sys.path.append('.')

# from prompt_template import llama_preamble, llama_query, mistral_preamble, mistral_query

def graphrag(graphrag_data, model_name, log_file, model=None, tokenizer=None):

    #TODO 数据集中已经有prompt，无需拼接
    # if "llama" in model_name.lower():
    #     preamble = llama_preamble
    #     query = llama_query
    # elif "mistral" in model_name.lower():
    #     preamble = mistral_preamble
    #     query = mistral_query
    # else:
    #     raise NotImplementedError
    
    from tqdm import tqdm
    all_labels = []
    data = []
    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        # question = item['question']
        # context = item['context']
        answer = item['answer']
        prompt = item['prompt']
        # # TODO(sanzo): remove this if
        # if 'context_str' not in item:
        #     context_str = ''.join(
        #     [''.join(kg_seqs) for kg_seqs in context])
        # else:
        #     context_str = item['context_str']

        # knowledge_sequences_str = context_str

        # query_ = query.format(question=question)
        # prompt = preamble + knowledge_sequences_str + query_

        import time
        generate_time = -time.time()
        generate, prompt_length = llm_generate(prompt=prompt,
                                model=model,
                                tokenizer=tokenizer)
        generate_time += time.time()
        
        # answer = [answer]
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        print_text(f'{prompt}\n', color='yellow')
        # print_text(f'query_{i}: {query_}\n', color='blue')
        # print_text(f'question_{i}: {question}\n', color='yellow')
        print_text(f'{generate}\n', color='green')
        print_text(f'answer_{i}: {answer}\n', color='blue')
        print_text(f'label_{i}: {label}\n', color='blue')
        print_text(f'accuracy_{i}: {accuracy}\n', color='green')
        print_text(f"generate_time_{i}: {generate_time}\n",
                   color='green')
        
        # item['preamble'] = preamble
        # item['query'] = query_
        item['answer'] = answer
        item['generated'] = generate
        item['label'] = label
        item['prompt'] = prompt
        item['accuracy'] = accuracy
        item['generate_time'] = generate_time
        item['prompt_length'] = prompt_length
        data.append(item)
        save_to_json(file_path=log_file, data=data)


    import numpy as np
    all_generate_time = [item['generate_time'] for item in data]
    avg_time = np.average(all_generate_time[3:])
    
    all_prompt_length = [item['prompt_length'] for item in data]
    avg_prompt_length = np.average(all_prompt_length[3:])


    print("average generate time:", avg_time)
    print("average prompt length:", avg_prompt_length)
    data.append({
        "avg_generate_time": avg_time,
        "avg_prompt_length": avg_prompt_length,
    })
    save_to_json(file_path=log_file, data=data)

    accuracy = get_accuracy(all_labels)
    print_text(f"accuracy: {accuracy}\n")
    return data


if __name__ == "__main__":
    flag = False # 默认不是Qwen模型
    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--model",
                        type=str,
                        default="/home/hdd/model/Meta-Llama-3-8B-Instruct")
    parser.add_argument('--device', type=int, default=0)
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
    model_name = args.model.split('/')[-1]
    dataset_name =args.dataset.split('/')[-1]

    if model_name == 'Qwen2.5-32B-Instruct':
        flag = True
    if flag == False:
        torch.cuda.set_device(args.device)

    model, tokenizer = load_llm(args.model, flag)
    # from utils import file_exist, read_json, save_to_json, get_date_now
    from utils import file_exist, read_json, save_to_json, create_dir
    from utils.base import get_date_now
    # data_file = f'./cache/{args.dataset}_ent{args.ent}_limit{args.limit}.json'
    data_file = args.dataset
    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)
    print(f"load from {data_file}")

    # log_file = f'./log/baseline_{model_name}_{dataset_name}_{get_date_now()}.json'

    create_dir(f'./log/50q/{model_name}')
    
    log_file = f'./log/50q/{model_name}/{dataset_name}_baseline_{get_date_now()}.json'



    data = graphrag(data, model_name, log_file, model=model, tokenizer=tokenizer)