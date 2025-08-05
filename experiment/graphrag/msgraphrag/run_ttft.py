import os

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/DepCache"

# dataset
rgb_ttft = f"{project_dir}/experiment/graphrag/msgraphrag/dataset_ttft/rgb_refine_ent10_pruning30.json"
multihop_ttft = f"{project_dir}/experiment/graphrag/msgraphrag/dataset_ttft/multihop_refine_ent10_pruning30.json"
dragonball_ttft = f"{project_dir}/experiment/graphrag/msgraphrag/dataset_ttft/dragonball_refine_ent10_pruning30.json"
# model


base_llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
base_mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
base_qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
base_qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"


def run_baseline(
    model_name,
    input_files,
    device,
    backend="sglang_depattn",
    max_tokens=0,
    num=-1,
):
    if backend == "vllm":
        if isinstance(device, str):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device.split())
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    else:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    for input_file in input_files:
        command = (
            f"python baseline.py --model {model_name} "
            f"--input_file {input_file} "
            f"--backend {backend}  --device {device} --num {num} --max_tokens {max_tokens} "
        )
        print("Running:", command)
        os.system(command)


run_baseline(
    model_name=base_llama3,
    input_files=[rgb_ttft, multihop_ttft, dragonball_ttft],
    num=-1,
    device=2,
    max_tokens=1,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_ttft, multihop_ttft, dragonball_ttft],
    num=-1,
    device=2,
    max_tokens=1,
    backend="huggingface",
)

run_baseline(
    model_name=base_llama3,
    input_files=[rgb_ttft, multihop_ttft, dragonball_ttft],
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_ttft, multihop_ttft, dragonball_ttft],
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang",
)
