import os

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


# def run_benchmark(
#     models,
#     datasets,
#     dists,
#     rates,
#     device,
#     port,
#     kv_mem_sizes,
#     cache_policys,
#     req_dists,
#     req_nums,
#     temp_windows=[50],
#     ent=-1,
#     batch_size=128,
#     window_sizes=[128],
#     disable_dummy=True,
#     jump_forward=True,
#     **kwargs,
# ):

#     for model in models:
#         for dataset in datasets:
#             for dist in dists:
#                 for rate in rates:
#                     for kv_mem_size in kv_mem_sizes:
#                         for req_num in req_nums:
#                             for req_dist in req_dists:
#                                 for cache_policy in cache_policys:
#                                     for ws in window_sizes:
#                                         for temp_w in temp_windows:
#                                             print(
#                                                 f"======================================"
#                                             )
#                                             print(f"Testing distribution: {dist}")
#                                             print(f"Test dataset: {dataset}")
#                                             print(f"Request rate: {rate} req/s")
#                                             print(f"Cache policy: {cache_policy} ")
#                                             print(f"Request dist: {req_dist} ")
#                                             print(f"Request num: {req_num} ")
#                                             print(f"KV cache size: {kv_mem_size} GB")
#                                             print(
#                                                 f"======================================"
#                                             )

#                                             # log_file = f"./log/{dataset}_{req_dist}_req{req_num}_win{window_size}_bs{batch_size}_{kv_mem_size}G.log"

#                                             log_file = f"./log/aa{dataset}_rate{rate}_mem{kv_mem_size}_reqn{req_num}_tempw{temp_w}_ws{ws}.log"

#                                             output_file = f"./result/{dataset}_{req_dist}_req{req_num}.log"

#                                             command = f"python throughput_ttft.py --model {model} --dataset {data_path[dataset]} --request-rate {rate}  --output-length {OUTPUT_LENGTH}  --distribution {dist} --log-file {log_file} --output-file {output_file} --device {device} --port {port} --ent {ent} --kv-mem-size  {kv_mem_size} --cache-policy  {cache_policy} --batch-size {batch_size} --window-size {ws}  --use-depattn --req-num {req_num} --req-dist {req_dist}"

#                                             if disable_dummy:
#                                                 command += " --disable-dummy-request"

#                                             if jump_forward:
#                                                 command += " --jump-forward"

#                                             if kwargs:
#                                                 for key, value in kwargs.items():
#                                                     command += f" --{key.replace('_', '-')} {value}"

#                                             print(f"{command=}")
#                                             # os.system(command)

#                                             if req_dist != "temporal":
#                                                 break


# datasets = ["rgb_path250_num200", "rgb_path300_num500","multihop_llama3","multihop_llama3_sim"]
datasets = ["rgb_path300_num500"]
# datasets = ["multihop_llama3"]
# datasets = ["rgb_llama3", "multihop_llama3"]
device = 2
# rates=[4, 6, 8, 10, 12, 15],
# kv_mem_sizes=[4, 6, 8, 10]
# kv_mem_sizes=[2, 4, 6, 8]
# kv_mem_sizes=[2,6,8]
# kv_mem_sizes = [16]
# kv_mem_sizes = [4, 8, 16]
kv_mem_sizes = [4]
# kv_mem_sizes = [8]
# kv_mem_sizes = [16]
# kv_mem_sizes=[10,12]
# kv_mem_sizes=[2,6,8,10,12]
# rates=[4, 7, 10]
rates = [8]
# rates = [4]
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
# window_sizes=[20, 40, 60]
window_sizes = [16, 32]
# window_sizes = [16]
# window_sizes = [32]
# window_sizes=[10, 20, 40, 60, 80, 100, 120]
# req_dists=["uniform", "zipf", "original", "temporal"]
# req_dists=["original"]
# req_dists = ["uniform", "temporal", "zipf"]
# req_dists = ["uniform"]
# req_dists = ["zipf"]
req_dists = ["temporal"]
# , "temporal"
# req_dists=["temporal"]
# req_nums=[300, 400, 500]
req_nums = [1000]
# req_nums=[500]
zipf_alpha = 1.2
temp_ratio = 0.6
# temp_windows=[50, 100, 200]
temp_windows = [50]
hist_weight = 0.2
future_weight = 0.8

# scheduler_policy = ['fcfs', 'lpm', 'lsp']
# scheduler_policy = ['fcfs', 'lpm']
# scheduler_policy = ["lpm"]
# scheduler_policy = ["lsp"]
scheduler_policy = ["fcfs"]
# scheduler_size = [32, 48, 64]
# scheduler_size = [32, 64]
scheduler_size = [32]
# scheduler_size = [16, 32]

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

                                        # CacheDemo(args).run()

                                        #    --device {device} --port {port} --ent {ent}   --batch-size {batch_size} --use-depattn  "

                                        # args.cache_policy = cache_policy
                                        # args.cache_policy = 'lru'

                                        # args.kv_mem_size = kv_mem_size
                                        # args.req_num = req_num
                                        # args.req_rate = rate
                                        # args.dataset = dataset
                                        # args.req_dist = req_dist
                                        # args.hist_weight = hist_weight
                                        # args.future_weight = future_weight
                                        # args.window_size = ws
                                        # args.temp_window = temp_w
                                        # args.temp_ratio = temp_ratio
                                        # args.batch_size = batch_size

                                        print(command, "\n")
                                        # os.system(command)
