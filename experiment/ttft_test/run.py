import asyncio
import os
import time

import numpy as np

from utils import create_dir

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/rag-cache"


# dataset
multihop_llama3 = f"{project_dir}/depattn/cache/multihop_ent10_pruning30_llama3.json"
multihop_mistral = f"{project_dir}/depattn/cache/multihop_ent10_pruning30_mistral.json"
multihop_qwen = f"{project_dir}/depattn/cache/multihop_ent10_pruning30_qwen.json"
rgb_llama3 = f"{project_dir}/depattn/cache/rgb_ent10_pruning30_llama3.json"
rgb_mistral = f"{project_dir}/depattn/cache/rgb_ent10_pruning30_mistral.json"
rgb_qwen = f"{project_dir}/depattn/cache/rgb_ent10_pruning30_qwen.json"


data_path = {
    "multihop_llama3": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_llama3.json",
    "multihop_mistral": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_mistral.json",
    "multihop_qwen": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_qwen.json",
    "rgb_llama3": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_llama3.json",
    "rgb_mistral": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_mistral.json",
    "rgb_qwen": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_qwen.json",
}


# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


NUM_CLIENTS = 50
OUTPUT_LENGTH = 1
NUM_ROUNDS = 1

MODEL_PATH = [llama3]
DATASETS = ["rgb_llama3", "multihop_llama3"]
DISTRIBUTIONS = ["poisson", "uniform"]
REQUEST_RATES = np.arange(1, 11, 2).tolist()
print(REQUEST_RATES)


create_dir("./log")
create_dir("./result")


def run_benchmark(device=0, port=31000, ent=-1):
    for model in MODEL_PATH:
        for dataset in DATASETS:
            for dist in DISTRIBUTIONS:
                for rate in REQUEST_RATES:
                    for attn in ["depattn", "selfattn"]:

                        use_dep = attn == "depattn"

                        print(f"======================================")
                        print(f"Running {attn} benchmark...")
                        print(f"Testing distribution: {dist}")
                        print(f"Test dataset: {dataset}")
                        print(f"Request rate: {rate} req/s")
                        print(f"======================================")

                        log_file = f"./log/{dataset}_{dist}_{attn}.log"
                        output_file = f"./result/{dataset}_{dist}_{attn}.log"

                        command = f"python throughput_ttft.py --model {model} --dataset {data_path[dataset]} --request-rate {rate} --num-clients {NUM_CLIENTS} --output-length {OUTPUT_LENGTH} --num-rounds {NUM_ROUNDS} --distribution {dist} --log-file {log_file} --output-file {output_file} --use-depattn {use_dep} --device {device} --port {port} --ent {ent}"

                        print(f"{command=}")
                        os.system(command)

                        time.sleep(1)


if __name__ == "__main__":

    # run all test
    run_benchmark(device=0, port=31000, ent=3)
