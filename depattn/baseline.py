# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
import time

import torch

# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)

# from transformers.cache_utils import DynamicCache
# from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (  # LlamaRotaryEmbedding, LlamaConfig,
    LlamaForCausalLM,
)

# from sklearn.model_selection import train_test_split


def load_llm(model_name):
    model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        # device_map=f"cuda:{device}",
        attn_implementation="sdpa",
    ).cuda()
    # attn_implementation="flash_attention_2")
    model.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False
    )

    return model, tokenizer


def llm_generate(prompt, model: LlamaForCausalLM, tokenizer: PreTrainedTokenizer):
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor(data=[input_ids], dtype=torch.int64).cuda()
    input_length = input_ids.size(-1)

    generation_config = GenerationConfig(
        do_sample=False,
        temperature=0,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=20,
        stop_strings=["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    )
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        tokenizer=tokenizer,
    )

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist())


import os

import third_party.sglang.python.sglang as sgl
from third_party.sglang.python.sglang.srt.server_args import ServerArgs

os.environ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"


def load_llm_sglang(model_name):
    server_args = ServerArgs(
        model_path=model_name,
        port=31000,
        host="127.0.0.1",
        device="cuda",
        base_gpu_id=2,
        context_length=10000,  # 输入长度会超过默认值，需要设置
        log_level="info",
        disable_overlap_schedule=True,
    )
    model = sgl.Engine(server_args=server_args)
    tokenizer = None
    return model, tokenizer


def llm_generate_sglang(prompt, model):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": 20,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }

    outputs = model.generate(prompt, sampling_params)
    print(outputs)
    print(type(outputs))
    return outputs.get("text", "").strip()


from third_party.sglang.python.sglang.srt.openai_api.protocol import DepCacheInfo


def llm_generate_sglang_depattn(prompt, system, context, query, model):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": 20,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }

    depcache_info = DepCacheInfo(system=system, context=context, query=query)
    outputs = model.generate(
        prompt=prompt, sampling_params=sampling_params, depcache_info=depcache_info
    )
    print(outputs)
    print(type(outputs))
    return outputs.get("text", "").strip()


from vllm import LLM, SamplingParams


def load_llm_vllm(model_name):
    model = LLM(
        model=model_name, gpu_memory_utilization=0.9, enable_prefix_caching=True
    )
    tokenizer = None
    return model, tokenizer


def llm_generate_vllm(prompt, model):
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=20,
        stop=["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    )

    outputs = model.generate(prompt, sampling_params)

    return outputs[0].outputs[0].text.strip()


import sys

from utils import checkanswer, get_accuracy

sys.path.append(".")

import numpy as np
from prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)


def graphrag(graphrag_data, model_name, log_file, backend, model=None, tokenizer=None):
    if "llama" in model_name.lower():
        preamble = llama_preamble
        query = llama_query
    elif "mistral" in model_name.lower():
        preamble = mistral_preamble
        query = mistral_query
    elif "qwen" in model_name.lower():
        preamble = qwen_preamble
        query = qwen_query
    else:
        raise NotImplementedError

    from tqdm import tqdm

    all_labels = []
    data = []
    all_time = []
    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        question = item["question"]
        context = item["context"]
        answer = item["answer"]
        # TODO(sanzo): remove this if
        if "context_str" not in item:
            context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
        else:
            context_str = item["context_str"]

        knowledge_sequences_str = context_str

        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        generate_time = -time.time()
        if backend == "sglang":
            generate = llm_generate_sglang(prompt=prompt, model=model)
        elif backend == "sglang_depattn":
            generate = llm_generate_sglang_depattn(
                prompt=prompt,
                system=preamble,
                context=context,
                query=query_,
                model=model,
            )
        elif backend == "vllm":
            generate = llm_generate_vllm(prompt=prompt, model=model)
        else:
            generate = llm_generate(prompt=prompt, model=model, tokenizer=tokenizer)
        generate_time += time.time()
        all_time.append(generate_time)

        # answer = [answer]
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        # print_text(f'{prompt}\n', color='yellow')
        # print_text(f'query_{i}: {query_}\n', color='blue')
        print_text(f"question_{i}: {question}\n", color="yellow")
        print_text(f"response_{i}: {generate}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        print_text(f"label_{i}: {label}\n", color="red")
        print_text(f"accuracy_{i}: {accuracy}\n", color="red")
        print_text(f"generate_time_{i}: {generate_time}\n", color="red")

        item["preamble"] = preamble
        item["query"] = query_
        item["answer"] = answer
        item["generated"] = generate
        item["label"] = label
        item["prompt"] = prompt
        item["accuracy"] = accuracy
        item["generate_time"] = generate_time
        data.append(item)
        save_to_json(file_path=log_file, data=data)

    accuracy = get_accuracy(all_labels)
    print_text(f"accuracy: {accuracy}\n")
    average_time = np.average(all_time[3:])
    print_text(f"average_time: {average_time}\n")
    return data


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s",
    )

    parser.add_argument(
        "--model", type=str, default="/home/hdd/model/Meta-Llama-3-8B-Instruct"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dataset", type=str, default="rgb")
    # parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--ent", type=int, default=10, help="number of entities")
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="number of triples retrieved for each entity",
    )
    parser.add_argument(
        "--pruning",
        type=int,
        default=-1,
        help="number of triples retrieved for each entity",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Select the inference backend.",
    )
    args = parser.parse_args()

    print(args)
    torch.cuda.set_device(args.device)
    if args.backend == "sglang" or args.backend == "sglang_depattn":
        model, tokenizer = load_llm_sglang(args.model)
    elif args.backend == "vllm":
        model, tokenizer = load_llm_vllm(args.model)
    else:
        model, tokenizer = load_llm(args.model)
    model_name = args.model.split("/")[-1]

    from utils import create_dir, file_exist, get_date_now, read_json, save_to_json

    create_dir(f"./cache/{model_name}")
    if args.pruning > 0:
        data_file = f"./cache/{args.dataset}_ent{args.ent}_pruning{args.pruning}.json"
        log_file = f"./cache/{model_name}/{args.dataset}_ent{args.ent}_pruning{args.pruning}_baseline_{get_date_now()}.json"
    else:
        data_file = f"./cache/{args.dataset}_ent{args.ent}_limit{args.limit}.json"
        log_file = f"./cache/{model_name}/{args.dataset}_ent{args.ent}_limit{args.limit}_baseline.json"
    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)
    print(f"load from {data_file}")

    data = graphrag(
        data, model_name, log_file, args.backend, model=model, tokenizer=tokenizer
    )
# sglang后端运行指令
# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset rgb  --ent 10 --pruning 30 --device 2 --backend sglang
# sglang_depattn后端运行指令
# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset rgb  --ent 10 --pruning 30 --device 2 --backend sglang_depattn
# vllm后端运行指令
# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset rgb  --ent 10 --pruning 30 --device 2 --backend vllm
