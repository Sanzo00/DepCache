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
from third_party.sglang.python.sglang.srt.mem_cache.radix_cache import RadixCache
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


def calculate_cache_hit(
    datas,
    log_file,
    tokenizer,
    ent,
):

    data = []
    cache_hit_rate = []
    tree = RadixCache(None, None, False)
    for i, item in enumerate(tqdm(datas, total=len(datas))):
        if ent == -1:
            context = item["context"]
        else:
            context = item["context"][:ent]
        id_q = item["id"]
        path_token_list = []
        all_hit_token_num = 0
        all_token_num = 0

        for subgraph in context:
            for path in subgraph:
                path_token = tokenizer.encode(path, add_special_tokens=False)

                value, last_node = tree.match_prefix(path_token)

                all_hit_token_num += len(value)
                all_token_num += len(path_token)
                path_token_list.append(path_token)

        for token in path_token_list:
            tree.insert(key=token, value=torch.tensor(token, dtype=torch.int64))

        cache_hit_rate.append(all_hit_token_num / all_token_num)
        print_text(f"id_question: {id_q}\n", color="blue")
        print_text(f"cache_hit_rate: {all_hit_token_num/all_token_num}\n", color="blue")

        item_new = {
            "id": id_q,
            "cache_hit_rate": all_hit_token_num / all_token_num,
        }
        data.append(item_new)
        save_to_json(file_path=log_file, data=data)

    avg_cache_hit_rate = np.average(cache_hit_rate)
    print_text(f"avg_cache_hit_rate: {avg_cache_hit_rate}\n", color="blue")
    data.append(
        {
            "avg_cache_hit_rate": avg_cache_hit_rate,
        }
    )
    save_to_json(file_path=log_file, data=data)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="model path compatible with Hugging Face Transformers",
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
        "--ent",
        type=int,
        default=-1,
        help="context num",
    )
    args = parser.parse_args()

    print(args)

    create_dir(f"./log/{args.log_dir}")
    data_file = args.input_file

    file_name = data_file.split("/")[-1]
    log_file = (
        f"./log/{args.log_dir}/{file_name[:-5]}_{get_date_now()}_num_{args.num}.json"
    )
    print("log_file:", log_file)

    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)
    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=args.model, use_fast=False
    )

    calculate_cache_hit(
        data[:num],
        log_file,
        tokenizer,
        args.ent,
    )
