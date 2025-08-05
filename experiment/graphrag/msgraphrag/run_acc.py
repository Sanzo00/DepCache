import os

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/DepCache"

# dataset
multihop_infer = f"{project_dir}/experiment/graphrag/msgraphrag/log/multihop_inference_query_refine_ent10_pruning30.json"
dragonball_summary = f"{project_dir}/experiment/graphrag/msgraphrag/log/dragonball_Summary_Question_refine_ent10_pruning30.json"
dragonball_summarization = f"{project_dir}/experiment/graphrag/msgraphrag/log/dragonball_Summarization_Question_refine_ent10_pruning30.json"
rgb_en = f"{project_dir}/experiment/graphrag/msgraphrag/log/rgb_en_refine_ent10_pruning30.json"
rgb_int = f"{project_dir}/experiment/graphrag/msgraphrag/log/rgb_en_int_refine_ent10_pruning30.json"
rgb_fact = f"{project_dir}/experiment/graphrag/msgraphrag/log/rgb_en_fact_refine_ent10_pruning30.json"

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
    input_files=[rgb_en, rgb_int, rgb_fact],
    num=-1,
    device=2,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_en, rgb_int, rgb_fact],
    num=-1,
    device=2,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_llama3,
    input_files=[rgb_int],
    num=-1,
    device=2,
    max_tokens=200,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_int],
    num=-1,
    device=2,
    max_tokens=200,
    backend="huggingface",
)

run_baseline(
    model_name=base_llama3,
    input_files=[multihop_infer],
    num=-1,
    device=1,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[multihop_infer],
    num=-1,
    device=2,
    max_tokens=20,
    backend="huggingface",
)

run_baseline(
    model_name=base_llama3,
    input_files=[dragonball_summarization, dragonball_summary],
    num=-1,
    device=0,
    max_tokens=200,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[dragonball_summarization, dragonball_summary],
    num=-1,
    device=0,
    max_tokens=200,
    backend="huggingface",
)
