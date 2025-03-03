import os

# dataset
multihop_llama3 = "./cache/multihop_ent10_pruning30_llama3_0-200.json"
multihop_mistral = "./cache/multihop_ent10_pruning30_mistral_0-200.json"
rgb_llama3 = "./cache/rgb_ent10_pruning30_llama3_0-300.json"
rgb_mistral = "./cache/rgb_ent10_pruning30_mistral_0-300.json"


# model
base_llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
base_mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
base_qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"
ft_llama3 = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_14-37-02/checkpoint-67"
ft_mistral = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"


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


# # # rgb llama3-8b
# run_baseline(model_name=base_llama3, input_file=rgb_llama3, num=-1, device=2, max_tokens=1, backend="sglang")
# run_baseline(model_name=base_llama3, input_file=rgb_llama3, num=-1, device=2, max_tokens=1, backend="sglang_depattn")
# run_baseline(model_name=base_llama3, input_file=rgb_llama3, num=-1, device=2, max_tokens=1, backend="vllm")

# # multihop llama3-8b
# run_baseline(model_name=base_llama3, input_file=multihop_llama3, num=-1, device=2, max_tokens=1, backend="sglang")
# run_baseline(model_name=base_llama3, input_file=multihop_llama3, num=-1, device=2, max_tokens=1, backend="sglang_depattn")
# run_baseline(model_name=base_llama3, input_file=multihop_llama3, num=-1, device=2, max_tokens=1, backend="vllm")


# # rgb mistral
# run_baseline(model_name=base_mistral, input_file=rgb_mistral, num=-1, device=2, max_tokens=1, backend="sglang")
# run_baseline(model_name=base_mistral, input_file=rgb_mistral, num=-1, device=2, max_tokens=1, backend="sglang_depattn")
# run_baseline(model_name=base_mistral, input_file=rgb_mistral, num=-1, device=2, max_tokens=1, backend="vllm")


# multihop mistral
# run_baseline(model_name=base_mistral, input_file=multihop_mistral, num=-1, device=2, max_tokens=1, backend="sglang")
# run_baseline(model_name=base_mistral, input_file=multihop_mistral, num=-1, device=2, max_tokens=1, backend="sglang_depattn")
# run_baseline(model_name=base_mistral, input_file=multihop_mistral, num=-1, device=2, max_tokens=1, backend="vllm")

# # rgb qwen2.5-32b
# run_baseline(model_name=base_qwen_32b, input_file=rgb_llama3, backend="sglang", num=10, device="1 2", max_tokens=1)
# run_baseline(model_name=base_qwen_32b, input_file=rgb_llama3, backend="sglang_depattn", num=10, device="1 2", max_tokens=1)
# run_baseline(model_name=base_qwen_32b, input_file=rgb_llama3, backend="vllm", num=10, device="1 2", max_tokens=1)

# # multihop qwen2.5-32b
# run_baseline(model_name=base_qwen_32b, input_file=multihop_llama3, backend="sglang", num=-1, device="1 2", max_tokens=1)
# run_baseline(model_name=base_qwen_32b, input_file=multihop_llama3, backend="sglang_depattn", num=-1, device="1 2", max_tokens=1)
# run_baseline(model_name=base_qwen_32b, input_file=multihop_llama3, backend="vllm", num=-1, device="1 2", max_tokens=1)
