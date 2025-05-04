import os

from utils import create_dir

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/rag-cache"


data_path = {
    "multihop_llama3": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_llama3.json",
    "multihop_mistral": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_mistral.json",
    "multihop_qwen_14b": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_qwen.json",
    "multihop_qwen_32b": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_qwen.json",
    "rgb_llama3": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_llama3.json",
    "rgb_mistral": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_mistral.json",
    "rgb_qwen_14b": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_qwen.json",
    "rgb_qwen_32b": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_qwen.json",
    "dragonball_llama3": f"{project_dir}/depattn/cache/dragonball_llama3.json",
    "dragonball_mistral": f"{project_dir}/depattn/cache/dragonball_mistral.json",
    "dragonball_qwen_14b": f"{project_dir}/depattn/cache/dragonball_qwen.json",
    "dragonball_qwen_32b": f"{project_dir}/depattn/cache/dragonball_qwen.json",
    "rgb_llama3_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_llama3.json",
    "rgb_mistral_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_mistral.json",
    "rgb_qwen_sim": f"{project_dir}/depattn/cache/rgb_ent10_pruning30_similary_qwen.json",
    "multihop_llama3_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_llama3.json",
    "multihop_mistral_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_mistral.json",
    "multihop_qwen_sim": f"{project_dir}/depattn/cache/multihop_ent10_pruning30_similary_qwen.json",
    "rgb_path300_num200": "/home/yuanh/rag-cache/depattn/cache/rgb_refine_path300_num200.json",
    "rgb_path300_num50": "/home/yuanh/rag-cache/depattn/cache/rgb_refine_path300_num50.json",
    "rgb_path200_num50": "/home/yuanh/rag-cache/depattn/cache/rgb_refine_path200_num50.json",
    "rgb_path250_num500": "/home/yuanh/rag-cache/depattn/cache/rgb_refine_path250_num500.json",
    "rgb_path300_num500": "/home/yuanh/rag-cache/depattn/cache/rgb_refine_path300_num500.json",
    "rgb_path300_num1000": "/home/yuanh/rag-cache/depattn/cache/rgb_refine_path300_num1000.json",
    "rgb_path250_num200": "/home/yuanh/rag-cache/depattn/cache/rgb_refine_path250_num200.json",
}


# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


OUTPUT_LENGTH = 1


create_dir("./log")
create_dir("./result")


def run_benchmark(
    models,
    datasets,
    dists,
    rates,
    device,
    port,
    kv_mem_sizes,
    cache_policys,
    req_dists,
    req_nums,
    temp_windows=[50],
    ent=-1,
    batch_size=128,
    window_sizes=[128],
    disable_dummy=True,
    jump_forward=True,
    enable_cpu_compute=True,
    use_depattn=True,
    **kwargs,
):

    for model in models:
        for dataset in datasets:
            for dist in dists:
                for rate in rates:
                    for kv_mem_size in kv_mem_sizes:
                        for req_num in req_nums:
                            for req_dist in req_dists:
                                for cache_policy in cache_policys:
                                    for ws in window_sizes:
                                        for temp_w in temp_windows:
                                            print(
                                                f"======================================"
                                            )
                                            print(f"Testing distribution: {dist}")
                                            print(f"Test dataset: {dataset}")
                                            print(f"Request rate: {rate} req/s")
                                            print(f"Cache policy: {cache_policy} ")
                                            print(f"Request dist: {req_dist} ")
                                            print(f"Request num: {req_num} ")
                                            print(f"KV cache size: {kv_mem_size} GB")
                                            print(
                                                f"======================================"
                                            )

                                            # log_file = f"./log/{dataset}_{req_dist}_req{req_num}_win{window_size}_bs{batch_size}_{kv_mem_size}G.log"

                                            log_file = (
                                                f"./log/{dataset}_mem{kv_mem_size}.log"
                                            )
                                            output_file = f"./result/{dataset}_mem{kv_mem_size}.log"
                                            # log_file = f"./log/{dataset}_mem{kv_mem_size}.log"

                                            # output_file = f"./result/{dataset}_{req_dist}_req{req_num}.log"

                                            command = f"python throughput_ttft.py --model {model} --dataset {data_path[dataset]} --request-rate {rate}  --output-length {OUTPUT_LENGTH}  --distribution {dist} --log-file {log_file} --output-file {output_file} --device {device} --port {port} --ent {ent} --kv-mem-size  {kv_mem_size} --cache-policy  {cache_policy} --batch-size {batch_size} --window-size {ws} --req-num {req_num} --req-dist {req_dist}"

                                            if use_depattn:
                                                command += " --use-depattn "

                                            if disable_dummy:
                                                command += " --disable-dummy-request"

                                            if jump_forward:
                                                command += " --jump-forward"

                                            if enable_cpu_compute:
                                                command += " --enable-cpu-compute"

                                            if kwargs:
                                                for key, value in kwargs.items():
                                                    command += f" --{key.replace('_', '-')} {value}"

                                            print(f"{command=}")
                                            os.system(command)

                                            # if req_dist != "temporal":
                                            #     break


# datasets = ["rgb_path250_num200", "rgb_path300_num500","multihop_llama3","multihop_llama3_sim"]
# datasets = ["rgb_path300_num500"]

models = ["/home/hdd/model/Qwen2.5-32B-Instruct"]
datasets = ["rgb_qwen_32b", "multihop_qwen_32b", "dragonball_qwen_32b"]
rate = [0.2]
kv_mem_size = [4]


# 优化方法：自注意力，依赖注意力，缓存替换算法，cpu offload计算


# # 0. Self Attention with LRU uniform
# use_depattn = False
# enable_cpu_compute = False
# time_per_token = 0.015
# cache_policy = ["lru"]
# req_dists = ["original"]
# disable_dummy = True

# 1. Dependency Attention with LRU uniform
use_depattn = True
enable_cpu_compute = False
time_per_token = 0.015
cache_policy = ["lru"]
req_dists = ["original"]
disable_dummy = False

# # # 2. Dependency Attention with LRU_future uniform
# use_depattn = True
# enable_cpu_compute = False
# time_per_token = 0.015
# cache_policy = ['lru_future']
# req_dists = ["original"]
# disable_dummy=False

# # 3. Dependency Attention with LRU_future uniform CPU precomputation
# use_depattn = True
# enable_cpu_compute = True
# time_per_token = 0.015
# cache_policy = ['lru_future']
# req_dists = ["original"]
# disable_dummy=False


# SelfAttention
run_benchmark(
    models=models,
    # datasets=  ["multihop_llama3"],
    datasets=datasets,
    dists=["poisson"],
    rates=rate,
    device="1 2",
    port=31000,
    kv_mem_sizes=kv_mem_size,
    cache_policys=cache_policy,
    req_dists=req_dists,  # ["uniform", "zipf", "original", "temporal"]
    req_nums=[200],
    ent=-1,
    batch_size=1,
    window_sizes=[16],
    temp_windows=[50],
    disable_dummy=disable_dummy,
    jump_forward=False,
    zipf_alpha=1.2,
    temp_ratio=0.6,
    hist_weight=0.2,
    future_weight=0.8,
    enable_cpu_compute=enable_cpu_compute,
    time_per_token=time_per_token,
    use_depattn=use_depattn,
)
