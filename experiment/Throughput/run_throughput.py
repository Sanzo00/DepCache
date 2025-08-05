import math
import os
import time

import numpy as np

from utils import create_dir

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/DepCache"

# dataset
data_path = {
    "multihop_llama3": f"{project_dir}/experiment/Throughput/data/multihop_refine_ent10_pruning30_llama3.json",
    "multihop_mistral": f"{project_dir}/experiment/Throughput/data/multihop_refine_ent10_pruning30_mistral.json",
    "multihop_qwen_14b": f"{project_dir}/experiment/Throughput/data/multihop_refine_ent10_pruning30_qwen.json",
    "multihop_qwen_32b": f"{project_dir}/experiment/Throughput/data/multihop_refine_ent10_pruning30_qwen.json",
    "rgb_llama3": f"{project_dir}/experiment/Throughput/data/rgb_refine_ent10_pruning30_llama3.json",
    "rgb_mistral": f"{project_dir}/experiment/Throughput/data/rgb_refine_ent10_pruning30_mistral.json",
    "rgb_qwen_14b": f"{project_dir}/experiment/Throughput/data/rgb_refine_ent10_pruning30_qwen.json",
    "rgb_qwen_32b": f"{project_dir}/experiment/Throughput/data/rgb_refine_ent10_pruning30_qwen.json",
    "dragonball_llama3": f"{project_dir}/experiment/Throughput/data/dragonball_refine_ent10_pruning30_llama3.json",
    "dragonball_mistral": f"{project_dir}/experiment/Throughput/data/dragonball_refine_ent10_pruning30_mistral.json",
    "dragonball_qwen_14b": f"{project_dir}/experiment/Throughput/data/dragonball_refine_ent10_pruning30_qwen.json",
    "dragonball_qwen_32b": f"{project_dir}/experiment/Throughput/data/dragonball_refine_ent10_pruning30_qwen.json",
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
    models, datasets, dists, rates, attns, device, port, ent=-1, backend="sglang"
):
    if backend == "vllm":
        if isinstance(device, str):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device.split())
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    else:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    for model in models:
        for dataset in datasets:
            for dist in dists:
                for rate in rates:
                    for attn in attns:

                        print(f"======================================")
                        print(f"Running {backend}_{attn} benchmark...")
                        print(f"Testing distribution: {dist}")
                        print(f"Test dataset: {dataset}")
                        print(f"Request rate: {rate} req/s")
                        print(f"======================================")

                        if backend == "vllm":
                            log_file = f"./log/{dataset}_{dist}_{attn}_{backend}.log"
                            output_file = (
                                f"./result/{dataset}_{dist}_{attn}_{backend}.log"
                            )
                        elif backend == "sglang":
                            log_file = f"./log/{dataset}_{dist}_{attn}.log"
                            output_file = f"./result/{dataset}_{dist}_{attn}.log"
                        else:
                            raise ValueError(f"Unknown backend: {backend}")

                        max_running_requests = math.ceil(rate)
                        print(f"max_running_requests:{max_running_requests}")
                        command = (
                            f"python throughput_ttft.py --model {model} --dataset {data_path[dataset]} "
                            f"--request-rate {rate} --num-clients {NUM_CLIENTS} --output-length {OUTPUT_LENGTH} --num-rounds {NUM_ROUNDS} "
                            f"--distribution {dist} --log-file {log_file} --output-file {output_file} "
                            f"--device {device} --port {port} --ent {ent} --max_running_requests {max_running_requests} --backend {backend}"
                        )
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

    ######################    model:llama   dataset:rgb
    rates = [0.3, 0.9, 1.5, 2.1, 2.7, 3.3, 3.6, 4.5, 7.5, 14.1, 19.2]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["rgb_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [
        0.3,
        0.6,
        0.9,
        1.2,
        1.8,
        2.0,
        2.1,
        2.2,
        2.4,
        2.7,
        3.3,
        4.5,
        5.4,
        8.1,
        8.4,
        10.5,
        11.1,
        19.5,
    ]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["rgb_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.9, 1.2, 1.8, 2.1, 2.4, 2.7, 3.3, 8.1, 11.1, 19.5]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["rgb_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:mistral   dataset:rgb
    rates = [0.3, 0.6, 0.9, 1.2, 1.8, 2.1, 2.4, 4.8, 9.6, 19.8]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["rgb_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 0.9, 1.2, 1.8, 2.4, 5.1, 9.6, 18.9]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["rgb_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 0.9, 1.2, 1.8, 2.4, 5.1, 18.9]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["rgb_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:qwen14b   dataset:rgb
    rates = [0.3, 0.9, 1.5, 2.1, 3.6, 14.1]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["rgb_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.4, 0.8, 1.0, 1.2, 1.8, 2.7, 5.4, 8.1, 11.1, 19.5]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["rgb_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.4, 0.8, 1.0, 1.2, 1.8, 2.7, 5.4, 19.5]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["rgb_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:qwen_32b   dataset:rgb
    rates = [0.3, 0.5, 0.7, 0.9, 1.1, 1.5, 2.7, 4.5]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["rgb_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.1, 19.5]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["rgb_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.4, 0.5, 0.8, 1.1, 19.5]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["rgb_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:llama3   dataset:multihop
    rates = [0.3, 1.8, 3.3, 5.4, 7.2, 9.9, 16.2]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["multihop_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 1.5, 2.4, 3.3, 4.2, 5.7, 6.0, 6.6, 9.6]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["multihop_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 1.5, 2.4, 3.3, 4.2, 6.6, 9.6]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["multihop_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:mistral   dataset:multihop
    rates = [0.3, 1.8, 3.3, 5.7, 7.2, 12.6, 18.3]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["multihop_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 1.5, 2.7, 3.0, 3.9, 6.3, 8.4, 18.9]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["multihop_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 1.5, 2.7, 3.0, 3.9, 6.3, 8.4, 18.9]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["multihop_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:qwen14b    dataset:multihop
    rates = [0.3, 1.8, 3.3, 5.4, 7.2, 7.8, 8.7]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["multihop_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.9, 1.8, 2.1, 2.4, 2.7, 6.0]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["multihop_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.9, 1.8, 2.4, 6.0]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["multihop_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:qwen32b    dataset:multihop
    rates = [0.3, 0.6, 1.2, 1.5, 1.8, 2.1, 2.4, 3.0, 5.0, 8.7]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["multihop_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 0.9, 1.2, 1.5, 2.1, 3.1, 5.7, 6.0]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["multihop_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 0.9, 1.2, 3.1, 5.7]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["multihop_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:llama3    dataset:dragonball
    rates = [0.3, 1.8, 3.3, 4.2, 5.1, 5.4, 16.2]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["dragonball_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.9, 1.5, 2.4, 2.8, 3.3, 4.2, 5.7, 6.0]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["dragonball_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.9, 1.5, 2.4, 2.8, 3.3, 4.2, 5.7, 6.0]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[llama3],
            datasets=["dragonball_llama3"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:mistral    dataset:dragonball
    rates = [0.3, 2.0, 3.0, 3.3, 4.5, 5.0, 7.2, 7.5, 7.8, 8.1]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["dragonball_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.9, 1.2, 1.5, 1.8, 2.4, 2.7, 3.0, 6.3, 8.4, 18.9]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["dragonball_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.9, 1.2, 1.5, 1.8, 2.4, 2.7, 3.0, 6.3, 8.4, 18.9]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[mistral],
            datasets=["dragonball_mistral"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:qwen14b   dataset:dragonball
    rates = [0.3, 0.6, 1.2, 2.3, 2.8, 6.0, 7.8]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["dragonball_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 0.9, 1.2, 1.8, 2.1, 2.4, 4.0, 6.0, 5.5]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["dragonball_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 0.9, 2.1, 2.4, 4.0, 6.0]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_14b],
            datasets=["dragonball_qwen_14b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device=2,
            port=34000,
            ent=8,
            backend="vllm",
        )

    ######################    model:qwen32b   dataset:dragonball
    rates = [0.3, 0.6, 1.2, 1.5, 1.8, 6.0, 8.7]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["dragonball_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["depattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 0.9, 1.2, 1.5, 2.1, 2.7, 3.3, 4.1, 3.9, 5.7]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["dragonball_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="sglang",
        )

    rates = [0.3, 0.6, 1.2, 1.5, 2.1, 2.7, 3.3, 3.9, 4.1]
    print(rates)
    for i in range(3):
        run_benchmark(
            models=[qwen_32b],
            datasets=["dragonball_qwen_32b"],
            dists=["uniform"],
            rates=rates,
            attns=["selfattn"],
            device="1 2",
            port=34000,
            ent=8,
            backend="vllm",
        )
