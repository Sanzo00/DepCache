import math
import os
import time

import numpy as np

from utils import create_dir

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/rag-cache"


# dataset
multihop_llama3 = f"{project_dir}/depattn/cache/multihop_ent10_pruning30_llama3.json"
rgb_llama3 = f"{project_dir}/depattn/cache/rgb_ent10_pruning30_llama3.json"
dragonball_llama3 = f"{project_dir}/depattn/cache/dragonball_llama3.json"

data_path = {
    "multihop_llama3": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_llama3.json",
    "rgb_llama3": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_llama3.json",
    "dragonball_llama3": f"{project_dir}/depattn/cache/dragonball_llama3.json",
}

# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


def run_cache_hit_rate(model, datasets, log_dir, num=-1, ent=-1):
    for dataset in datasets:
        command = (
            f"python cache_hit_rate.py --model {model} --input_file {data_path[dataset]} "
            f"--log_dir {log_dir} --num {num} --ent {ent}"
        )
        print(f"{command=}")
        os.system(command)


run_cache_hit_rate(
    model=llama3,
    # datasets=["dragonball_llama3"],
    datasets=["rgb_llama3", "multihop_llama3", "dragonball_llama3"],
    log_dir="cache_hit_rate1",
    num=-1,
    ent=-1,
)
