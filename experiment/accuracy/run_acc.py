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

# rgb_llama3 = f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30_llama3_0-300.json"
# rgb_mistral = f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30_mistral_0-300.json"


# rgb_llama3 = "./cache/rgb_ent10_pruning30_llama3_0-300.json"
# rgb_mistral = "./cache/rgb_ent10_pruning30_mistral_0-300.json"

# multihop_llama3 = "./cache/multihop_ent10_pruning30_llama3_0-200.json"
# multihop_mistral = "./cache/multihop_ent10_pruning30_mistral_0-200.json"

rgb_qwen = f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30_qwen.json"

dragon_llama3 = f"{home_dir}/rag-cache/depattn/cache/dragonball_llama3.json"
dragon_mistral = f"{home_dir}/rag-cache/depattn/cache/dragonball_mistral.json"
dragon_qwen = f"{home_dir}/rag-cache/depattn/cache/dragonball_qwen.json"

# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
llama3_block = f"{home_dir}/rag-cache/depattn/model/Meta-Llama-3-8B-Instruct-2025-02-02_14-37-02/checkpoint-67"
llama3_block_system = f"{home_dir}/rag-cache/depattn/model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"


mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
mistral_block = f"{home_dir}/rag-cache/depattn/model/Mistral-7B-Instruct-v0.3-2025-02-02_20-11-29/checkpoint-67"
mistral_block_system = f"{home_dir}/rag-cache/depattn/model/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/checkpoint-67"


qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


def run_baseline(model_name, input_file, device, log_dir, max_tokens=20, num=-1, bg=""):
    if not isinstance(input_file, list):
        input_file = [input_file]

    for input in input_file:
        command = (
            f"python baseline_g.py --model {model_name} "
            f"--input_file {input} "
            f"--device {device} --num {num} --max_tokens {max_tokens} --log_dir {log_dir} {bg}"
        )
        print("Running:", command)
        os.system(command)


def run_depattn(
    model_name,
    log_dir,
    mode="block_system",
    input_file=rgb_llama3,
    device="2",
    max_tokens=20,
    bg="",
):
    if not isinstance(input_file, list):
        input_file = [input_file]

    for input in input_file:
        command = (
            f"python depattn_g.py --model_name {model_name} "
            f"--mode {mode} --input_file {input} --device {device} --max_tokens {max_tokens} --log_dir {log_dir} {bg}"
        )
        print("Running:", command)
        os.system(command)


################## depattn without FT

# run_depattn(llama3,"without_ft", "block_system", [rgb_llama3, multihop_llama3], device=0, max_tokens=20, bg="&")
# run_depattn(llama3,"without_ft", "block", [rgb_llama3, multihop_llama3], device=1, max_tokens=20, bg="&")

# run_depattn(mistral,"without_ft", "block_system", [rgb_mistral, multihop_mistral], device=2, max_tokens=20, bg="&")
# run_depattn(mistral,"without_ft", "block", [rgb_mistral, multihop_mistral], device=2, max_tokens=20, bg="&")

# run_depattn(mistral,"without_ft", "block_system", dragon_mistral, device=0, max_tokens=200, bg="&")
# run_depattn(mistral,"without_ft", "block", dragon_mistral, device=1, max_tokens=200, bg="&")

# run_depattn(llama3,"without_ft", "block_system", dragon_llama3, device=1, max_tokens=200)
# run_depattn(llama3,"without_ft", "block", dragon_llama3, device=1, max_tokens=200)


################## depattn with FT

# run_depattn(llama3_block_system,"with_ft","block_system",[rgb_llama3, multihop_llama3],device=0, bg='&')
# run_depattn(llama3_block,"with_ft","block",[rgb_llama3, multihop_llama3],device=1, bg='&')

# run_depattn(mistral_block_system,"with_ft","block_system",[rgb_mistral, multihop_mistral],device=2, bg='&')
# run_depattn(mistral_block,"with_ft", "block",[rgb_mistral, multihop_mistral],device=0, bg='&')

# run_depattn(mistral_block_system,"with_ft","block_system",dragon_mistral,device=1, max_tokens=200, bg='&')
# run_depattn(mistral_block,"with_ft","block",dragon_mistral,device=2, max_tokens=200, bg='&')

# run_depattn(llama3_block_system,"with_ft","block_system",dragon_llama3,device=0, max_tokens=200,bg='&')
# run_depattn(llama3_block,"with_ft","block",dragon_llama3,device=1, max_tokens=200,bg='&')


################## baseline
# run_baseline(model_name=mistral, input_file=[rgb_mistral, multihop_mistral],log_dir="baseline", num=-1, device=1, max_tokens=20, bg='&')

# run_baseline(model_name=llama3, input_file=[rgb_llama3, multihop_llama3],log_dir="baseline", num=-1, device=2, max_tokens=20, bg='&')

# run_baseline(model_name=llama3, input_file=dragon_llama3,log_dir="baseline", num=-1, device=1, max_tokens=200, bg='&')
# run_baseline(model_name=mistral, input_file=dragon_mistral,log_dir="baseline", num=-1, device=0, max_tokens=200, bg='&')
