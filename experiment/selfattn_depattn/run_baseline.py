import os

from utils import file_exist

home_dir = os.path.expanduser("~")

print(f"{home_dir=}")

assert file_exist(f"{home_dir}/rag-cache/depattn/cache")

# dataset
multihop_llama3 = (
    f"{home_dir}/rag-cache/depattn/cache/multihop_ent10_pruning30_llama3.json"
)
multihop_mistral = (
    f"{home_dir}/rag-cache/depattn/cache/multihop_ent10_pruning30_mistral.json"
)
multihop_qwen = f"{home_dir}/rag-cache/depattn/cache/multihop_ent10_pruning30_qwen.json"
rgb_llama3 = f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30_llama3.json"
rgb_mistral = f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30_mistral.json"
rgb_qwen = f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30_qwen.json"
dragonball_llama3 = f"{home_dir}/rag-cache/depattn/cache/dragonball_llama3.json"
dragonball_mistral = f"{home_dir}/rag-cache/depattn/cache/dragonball_mistral.json"
dragonball_qwen = f"{home_dir}/rag-cache/depattn/cache/dragonball_qwen.json"

rgb_refine = (
    "/home/yuanh/rag-cache/depattn/cache/rgb_refine_ent100_pruning500.json0-300"
)
multihop_refine = (
    "/home/yuanh/rag-cache/depattn/cache/multihop_refine_ent100_pruning1000.json0-300"
)

# model
base_llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
base_mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
base_qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
base_qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


def run_baseline(
    model_name,
    input_file,
    log_dir,
    device,
    backend="sglang_depattn",
    max_tokens=0,
    num=-1,
    token_num=-1,
    flush=True,
):
    if not isinstance(input_file, list):
        input_file = [input_file]
    if not isinstance(token_num, list):
        token_num = [token_num]

    for input in input_file:
        for token in token_num:
            command = (
                f"python baseline.py --model {model_name} "
                f"--input_file {input} "
                f"--backend {backend} --device {device} --num {num} --max_tokens {max_tokens} --token_num {token} --log_dir {log_dir} "
            )
            if flush:
                command += " --flush"
            print("Running:", command)
            os.system(command)


################################### without cache
#################### llama3-8b
run_baseline(
    model_name=base_llama3,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT/Llama3-8B",
    num=55,
    device=1,
    max_tokens=1,
    backend="sglang",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
)
run_baseline(
    model_name=base_llama3,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT/Llama3-8B",
    num=55,
    device=2,
    max_tokens=1,
    backend="sglang_depattn",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
)


# #################### mistral-7b
# run_baseline(
#     model_name=base_mistral,
#     input_file=[rgb_refine, multihop_refine],
#     log_dir="TTFT/Mistral0.3-7B",
#     num=55,
#     device=2,
#     max_tokens=1,
#     backend="sglang",
#     token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
# )
# run_baseline(
#     model_name=base_mistral,
#     input_file=[rgb_refine, multihop_refine],
#     log_dir="TTFT/Mistral0.3-7B",
#     num=55,
#     device=2,
#     max_tokens=1,
#     backend="sglang_depattn",
#     token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
# )


# #################### qwen2.5-14b
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=[rgb_refine, multihop_refine],
#     log_dir="TTFT/Qwen2.5-14B",
#     num=55,
#     device=2,
#     max_tokens=1,
#     backend="sglang",
#     token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
# )
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=[rgb_refine, multihop_refine],
#     log_dir="TTFT/Qwen2.5-14B",
#     num=55,
#     device=2,
#     max_tokens=1,
#     backend="sglang_depattn",
#     token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
# )


# #################### qwen2.5-32b
run_baseline(
    model_name=base_qwen_32b,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT/Qwen2.5-32B",
    num=55,
    device="1 2",
    max_tokens=1,
    backend="sglang",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT/Qwen2.5-32B",
    num=55,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
)


################################### with cache

#################### llama3-8b
run_baseline(
    model_name=base_llama3,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT_cache/Llama3-8B",
    num=55,
    device=0,
    max_tokens=1,
    backend="sglang",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
    flush=False,
)
run_baseline(
    model_name=base_llama3,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT_cache/Llama3-8B",
    num=55,
    device=0,
    max_tokens=1,
    backend="sglang_depattn",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
    flush=False,
)


# # #################### qwen2.5-32b
run_baseline(
    model_name=base_qwen_32b,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT_cache/Qwen2.5-32B",
    num=55,
    device="1 2",
    max_tokens=1,
    backend="sglang",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
    flush=False,
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=[rgb_refine, multihop_refine],
    log_dir="TTFT_cache/Qwen2.5-32B",
    num=55,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
    token_num=[1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000],
    flush=False,
)
