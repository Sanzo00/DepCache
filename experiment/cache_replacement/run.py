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


create_dir("./log")
create_dir("./result")


def run_benchmark(
    models,
    datasets,
    dists,
    rates,
    attns,
    device,
    port,
    kv_mem_sizes,
    cache_policys,
    ent=-1,
):

    for model in models:
        for dataset in datasets:
            for dist in dists:
                for rate in rates:
                    for attn in attns:
                        for kv_mem_size in kv_mem_sizes:
                            for cache_policy in cache_policys:
                                print(f"======================================")
                                print(f"Running {attn} benchmark...")
                                print(f"Testing distribution: {dist}")
                                print(f"Test dataset: {dataset}")
                                print(f"Request rate: {rate} req/s")
                                print(f"Cache policy: {cache_policy} ")
                                print(f"KV cache size: {kv_mem_size} GB")
                                print(f"======================================")

                                log_file = f"./log/{dataset}_{dist}_{attn}.log"
                                output_file = f"./result/{dataset}_{dist}_{attn}.log"

                                command = f"python throughput_ttft.py --model {model} --dataset {data_path[dataset]} --request-rate {rate} --num-clients {NUM_CLIENTS} --output-length {OUTPUT_LENGTH} --num-rounds {NUM_ROUNDS} --distribution {dist} --log-file {log_file} --output-file {output_file} --device {device} --port {port} --ent {ent} --kv-mem-size  {kv_mem_size} --cache-policy  {cache_policy}"

                                if attn == "depattn":
                                    command += " --use-depattn"

                                print(f"{command=}")
                                os.system(command)

                                time.sleep(1)


if __name__ == "__main__":
    # run_all_test()
    # rates = np.arange(1, 5.5, 0.5).tolist()
    # dists = ["poisson", "uniform"]
    # rates = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    # rates = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0]

    # rates = np.arange(0.3, 20.1, 0.3).tolist()
    # rates = np.round(np.arange(0.3, 10.1, 0.3), 1).tolist()
    # print(rates)

    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["multihop_llama3"],
            dists=["poisson"],
            rates=[4],
            attns=["depattn"],
            kv_mem_sizes=[1],
            cache_policys=["lru", "lfu"],
            device=2,
            port=34000,
            ent=8,
        )

    # for i in range(3):
    #     run_benchmark(
    #         models=[mistral],
    #         datasets=["rgb_mistral", "multihop_mistral"],
    #         # models=[llama3],
    #         # datasets=["multihop_llama3"],
    #         dists=['uniform'],
    #         rates=rates,
    #         attns=["depattn", "selfattn"],
    #         # attns=["depattn"],
    #         device=2,
    #         port=32000,
    #         ent=8,
    #     )
