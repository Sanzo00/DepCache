import os

# dataset
rgb_llama3 = "../../depattn/cache/rgb_ent10_pruning30_llama3.json"
rgb_mistral = "../../depattn/cache/rgb_ent10_pruning30_mistral.json"
rgb_qwen = "../../depattn/cache/rgb_ent10_pruning30_qwen.json"

multihop_llama3 = "../../depattn/cache/multihop_ent10_pruning30_llama3.json"
multihop_mistral = "../../depattn/cache/multihop_ent10_pruning30_mistral.json"
multihop_qwen = "../../depattn/cache/multihop_ent10_pruning30_qwen.json"

dragonball_llama3 = "../../depattn/cache/dragonball_llama3.json"
dragonball_mistral = "../../depattn/cache/dragonball_mistral.json"
dragonball_qwen = "../../depattn/cache/dragonball_qwen.json"

# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_7b = "/home/hdd/model/Qwen2.5-7B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"


def run_graphrag_generation_overhead(
    model_name,
    input_file,
    device,
    backend="huggingface",
    max_tokens=1,
    num=-1,
    ent=10,
    limit=30,
):
    if backend == "huggingface":
        if isinstance(device, str):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device.split())
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    else:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    command = (
        f"python graphrag_generation_overhead.py --model {model_name} "
        f"--input_file {input_file} "
        f"--backend {backend}  --device {device} --num {num} --max_tokens {max_tokens} --ent {ent} --limit {limit}"
    )
    print("Running:", command)
    os.system(command)


########################################## huggingface
##################### llama3-8b
run_graphrag_generation_overhead(
    model_name=llama3,
    input_file=rgb_llama3,
    device=1,
    num=-1,
    max_tokens=1,
    backend="huggingface",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=llama3,
    input_file=multihop_llama3,
    device=1,
    num=-1,
    max_tokens=1,
    backend="huggingface",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=llama3,
    input_file=dragonball_llama3,
    device=1,
    num=-1,
    max_tokens=1,
    backend="huggingface",
    ent=10,
    limit=30,
)

##################### qwen2.5-32b
run_graphrag_generation_overhead(
    model_name=qwen_32b,
    input_file=rgb_qwen,
    device="1 2",
    num=-1,
    max_tokens=1,
    backend="huggingface",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=qwen_32b,
    input_file=multihop_qwen,
    device="1 2",
    num=-1,
    max_tokens=1,
    backend="huggingface",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=qwen_32b,
    input_file=dragonball_qwen,
    device="1 2",
    num=-1,
    max_tokens=1,
    backend="huggingface",
    ent=10,
    limit=30,
)


######################################### sglang
#################### llama3-8b
run_graphrag_generation_overhead(
    model_name=llama3,
    input_file=rgb_llama3,
    device=1,
    num=-1,
    max_tokens=1,
    backend="sglang",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=llama3,
    input_file=multihop_llama3,
    device=1,
    num=-1,
    max_tokens=1,
    backend="sglang",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=llama3,
    input_file=dragonball_llama3,
    device=1,
    num=-1,
    max_tokens=1,
    backend="sglang",
    ent=10,
    limit=30,
)

##################### qwen2.5-32b
run_graphrag_generation_overhead(
    model_name=qwen_32b,
    input_file=rgb_qwen,
    device="1 2",
    num=-1,
    max_tokens=1,
    backend="sglang",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=qwen_32b,
    input_file=multihop_qwen,
    device="1 2",
    num=-1,
    max_tokens=1,
    backend="sglang",
    ent=10,
    limit=30,
)
run_graphrag_generation_overhead(
    model_name=qwen_32b,
    input_file=dragonball_qwen,
    device="1 2",
    num=-1,
    max_tokens=1,
    backend="sglang",
    ent=10,
    limit=30,
)
