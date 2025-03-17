# from llama_index.core.utils import print_text
import argparse
import sys
import time

import numpy as np
import torch
from llama_index.core.utils import print_text
from tqdm import tqdm
from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)

import third_party.sglang.python.sglang as sgl
from depattn.prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
from utils import (
    checkanswer,
    create_dir,
    file_exist,
    get_accuracy,
    get_date_now,
    read_json,
    save_to_json,
)

sys.path.append(".")


def calculate_prompt_length(
    graphrag_data,
    model_name,
    log_file,
    tokenizer,
    prompt_length=8000,
):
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

    data = []
    num = 0  # 统计长度小于设定的prompt_length的问题数量
    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        flag = True
        question = item["question"]
        context = item["context"]
        answer = item["answer"]

        # context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
        # 忽略path等于1的subgraph
        context_str = "".join(
            ["".join(kg_seqs) for kg_seqs in context if len(kg_seqs) > 1]
        )
        query_ = query.format(question=question)
        knowledge_sequences_str = context_str
        prompt = preamble + knowledge_sequences_str + query_

        prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        print("len(prompt_tokens):", len(prompt_tokens))
        if len(prompt_tokens) < prompt_length:
            flag = False
            num += 1

        print_text(f"question_{i}: {question}\n", color="blue")
        print_text(f"len(prompt_tokens)_{i}: {len(prompt_tokens)}\n", color="green")
        print_text(f"flag_{i}: {flag}\n", color="green")
        item["preamble"] = preamble
        item["query"] = query_
        item["answer"] = answer
        item["flag"] = flag
        item["len(prompt_tokens)"] = len(prompt_tokens)
        data.append(item)
        save_to_json(file_path=log_file, data=data)

    data.append(
        {
            "len(graphrag_data)": len(graphrag_data),
            "num": num,
        }
    )
    print_text(f"{data[-1]}\n", color="yellow")
    save_to_json(file_path=log_file, data=data)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, default="/home/hdd/model/Meta-Llama-3-8B-Instruct"
    )
    parser.add_argument(
        "--device", type=int, nargs="+", default=[0], help="List of device IDs"
    )
    parser.add_argument(
        "--input_file",
        type=str,
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default="",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--prompt_length",
        type=int,
        default=8000,
    )
    args = parser.parse_args()

    print(args)
    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=args.model, use_fast=False
    )
    create_dir(f"./log/{args.log_dir}")
    data_file = args.input_file
    if "checkpoint" in args.model:
        model_name = args.model.split("/")[-2]
    else:
        model_name = args.model.split("/")[-1]
    file_name = data_file.split("/")[-1]
    log_file = (
        f"./log/{args.log_dir}/{model_name}_{file_name[:-5]}_{get_date_now()}.json"
    )
    print("log_file:", log_file)
    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)

    data = data[: args.num]
    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)
    calculate_prompt_length(
        data[:num],
        model_name,
        log_file,
        tokenizer=tokenizer,
        prompt_length=args.prompt_length,
    )
