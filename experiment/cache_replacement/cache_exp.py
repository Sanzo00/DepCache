import os

from utils import create_dir

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/DepCache"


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
    "rgb_path300_num200": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num200.json",
    "rgb_path300_num50": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num50.json",
    "rgb_path200_num50": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path200_num50.json",
    "rgb_path250_num500": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path250_num500.json",
    "rgb_path300_num500": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num500.json",
    "rgb_path300_num1000": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path300_num1000.json",
    "rgb_path250_num200": "/home/yuanh/DepCache/depattn/cache/rgb_refine_path250_num200.json",
}


# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


OUTPUT_LENGTH = 1


create_dir("./log")
create_dir("./result")

# datasets = ["rgb_path250_num200", "rgb_path300_num500","multihop_llama3","multihop_llama3_sim"]
datasets = ["rgb_path300_num500"]
# datasets = ["multihop_llama3"]
# datasets = ["rgb_llama3", "multihop_llama3"]
device = 2
kv_mem_sizes = [4]
rates = [8]
cache_policys = [
    # "lru",
    "lfu_future",
    # "lru_future",
    # "lfu",
    # "pgdsf",
    # "pgdsf_future",
]
ent = -1
batch_size = 8
window_sizes = [16, 32]
# req_dists=["uniform", "zipf", "original", "temporal"]
req_dists = ["temporal"]
req_nums = [500]
zipf_alpha = 1.2
temp_ratio = 0.6
temp_windows = [50]
hist_weight = 0.2
future_weight = 0.8

# scheduler_policy = ['fcfs', 'lpm', 'lsp']
scheduler_policy = ["fcfs"]
scheduler_size = [32]

bg = "&"

for dataset in datasets:
    for kv_mem_size in kv_mem_sizes:
        for rate in rates:
            for req_num in req_nums:
                for req_dist in req_dists:
                    for cache_policy in cache_policys:
                        for ws in window_sizes:
                            for temp_w in temp_windows:
                                for policy in scheduler_policy:
                                    for s_size in scheduler_size:

                                        log_file = (
                                            f"./log/{dataset}_mem{kv_mem_size}.log"
                                        )
                                        output_file = (
                                            f"./result/{dataset}_mem{kv_mem_size}.log"
                                        )

                                        command = f"python cache_demo.py --dataset {dataset} --cache-policy  {cache_policy} --kv-mem-size  {kv_mem_size} --req-num {req_num} --req-rate {rate} --req-dist {req_dist} --hist-weight {hist_weight}  --future-weight {future_weight}  --window-size {ws} --temp-window {temp_w} --temp-ratio {temp_ratio} --batch-size {batch_size} --log-file {log_file} --output-file {output_file} --scheduler-policy {policy} --scheduler-size {s_size} {bg}"

                                        print(command, "\n")
                                        # os.system(command)
