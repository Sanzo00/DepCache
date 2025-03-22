import os
import time

import numpy as np

from utils import create_dir

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/rag-cache"


data_path = {
    "multihop_llama3": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_llama3.json",
    "multihop_mistral": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_mistral.json",
    "multihop_qwen": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_qwen.json",
    "rgb_llama3": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_llama3.json",
    "rgb_mistral": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_mistral.json",
    "rgb_qwen": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_qwen.json",
    "rgb_llama3_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_llama3.json",
    "rgb_mistral_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_mistral.json",
    "rgb_qwen_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_qwen.json",
    "multihop_llama3_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_llama3.json",
    "multihop_mistral_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_mistral.json",
    "multihop_qwen_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_qwen.json",
}


# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


NUM_CLIENTS = 100000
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
    is_random=True,
    batch_size=128,
    window_size=128,
    disable_dummy=True,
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

                                is_random_str = "_random" if is_random else ""
                                log_file = f"./log/{dataset}_win{window_size}_bs{batch_size}_mem{kv_mem_size}{is_random_str}.log"
                                output_file = f"./result/{dataset}_{dist}_{attn}.log"

                                command = f"python throughput_ttft.py --model {model} --dataset {data_path[dataset]} --request-rate {rate} --num-clients {NUM_CLIENTS} --output-length {OUTPUT_LENGTH} --num-rounds {NUM_ROUNDS} --distribution {dist} --log-file {log_file} --output-file {output_file} --device {device} --port {port} --ent {ent} --kv-mem-size  {kv_mem_size} --cache-policy  {cache_policy} --batch-size {batch_size} --window-size {window_size}"

                                if attn == "depattn":
                                    command += " --use-depattn"
                                if is_random:
                                    command += " --random"

                                if disable_dummy:
                                    command += " --disable-dummy-request"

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

    # for i in range(3):
    run_benchmark(
        models=[llama3],
        datasets=["multihop_llama3_sim"],
        # datasets=["multihop_llama3"],
        # datasets=["multihop_llama3","multihop_llama3_sim"],
        dists=["poisson"],
        rates=[10],
        attns=["depattn"],
        # kv_mem_sizes=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
        kv_mem_sizes=[0.4],
        cache_policys=[
            "lru",
            "lru_future",
            "lfu",
            "lfu_future",
            "pgdsf",
            "pgdsf_future",
        ],
        device=1,
        port=34000,
        ent=4,
        is_random=False,
        batch_size=3,
        window_size=5,
        disable_dummy=True,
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
