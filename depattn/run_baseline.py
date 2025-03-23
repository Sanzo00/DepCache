import os

# dataset
multihop_llama3 = "./cache/multihop_ent10_pruning30_llama3.json"
multihop_mistral = "./cache/multihop_ent10_pruning30_mistral.json"
multihop_qwen = "./cache/multihop_ent10_pruning30_qwen.json"
rgb_llama3 = "./cache/rgb_ent10_pruning30_llama3.json"
rgb_mistral = "./cache/rgb_ent10_pruning30_mistral.json"
rgb_qwen = "./cache/rgb_ent10_pruning30_qwen.json"
dragonball_llama3 = "./cache/dragonball_llama3.json"
dragonball_mistral = "./cache/dragonball_mistral.json"
dragonball_qwen = "./cache/dragonball_qwen.json"

# model
base_llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
base_mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
base_qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
base_qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"

# ft_llama3 = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_14-37-02/checkpoint-67"
# ft_mistral = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"


def run_baseline(
    model_name,
    input_file,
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

    command = (
        f"python baseline.py --model {model_name} "
        f"--input_file {input_file} "
        f"--backend {backend}  --device {device} --num {num} --max_tokens {max_tokens} "
    )
    print("Running:", command)
    os.system(command)


#################### llama3-8b
run_baseline(
    model_name=base_llama3,
    input_file=rgb_llama3,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_llama3,
    input_file=rgb_llama3,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_llama3,
    input_file=rgb_llama3,
    num=-1,
    device=2,
    max_tokens=1,
    backend="vllm",
)

run_baseline(
    model_name=base_llama3,
    input_file=multihop_llama3,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_llama3,
    input_file=multihop_llama3,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_llama3,
    input_file=multihop_llama3,
    num=-1,
    device=2,
    max_tokens=1,
    backend="vllm",
)


#################### mistral-7b
run_baseline(
    model_name=base_mistral,
    input_file=rgb_mistral,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_mistral,
    input_file=rgb_mistral,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_mistral,
    input_file=rgb_mistral,
    num=-1,
    device=2,
    max_tokens=1,
    backend="vllm",
)

run_baseline(
    model_name=base_mistral,
    input_file=multihop_mistral,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_mistral,
    input_file=multihop_mistral,
    num=-1,
    device=2,
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_mistral,
    input_file=multihop_mistral,
    num=-1,
    device=2,
    max_tokens=1,
    backend="vllm",
)


#################### qwen2.5-14b
run_baseline(
    model_name=base_qwen_14b,
    input_file=rgb_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_qwen_14b,
    input_file=rgb_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_qwen_14b,
    input_file=rgb_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="vllm",
)

run_baseline(
    model_name=base_qwen_14b,
    input_file=multihop_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_qwen_14b,
    input_file=multihop_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_qwen_14b,
    input_file=multihop_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="vllm",
)

run_baseline(
    model_name=base_qwen_14b,
    input_file=dragonball_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_qwen_14b,
    input_file=dragonball_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_qwen_14b,
    input_file=dragonball_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="vllm",
)

#################### qwen2.5-32b
run_baseline(
    model_name=base_qwen_32b,
    input_file=rgb_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=rgb_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=rgb_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="vllm",
)

run_baseline(
    model_name=base_qwen_32b,
    input_file=multihop_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=multihop_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=multihop_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="vllm",
)

run_baseline(
    model_name=base_qwen_32b,
    input_file=dragonball_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang",
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=dragonball_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="sglang_depattn",
)
run_baseline(
    model_name=base_qwen_32b,
    input_file=dragonball_qwen,
    num=-1,
    device="1 2",
    max_tokens=1,
    backend="vllm",
)
