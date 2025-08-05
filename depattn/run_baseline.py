import os

home_dir = os.path.expanduser("~")
project_dir = f"{home_dir}/DepCache"

# dataset
multihop_infer = (
    f"{project_dir}/depattn/log/multihop_inference_query_refine_ent10_pruning30.json"
)
dragonball_summary = (
    f"{project_dir}/depattn/log/dragonball_Summary_Question_refine_ent10_pruning30.json"
)
dragonball_summarization = f"{project_dir}/depattn/log/dragonball_Summarization_Question_refine_ent10_pruning30.json"
rgb_en = f"{project_dir}/depattn/log/rgb_en_refine_ent10_pruning30.json"
rgb_int = (
    f"{project_dir}/depattn/log/rgb_en_int_refine_ent10_pruning30_subquestions.json"
)
rgb_fact = f"{project_dir}/depattn/log/rgb_en_fact_refine_ent10_pruning30.json"
multihop_llama3 = "./cache/multihop_ent10_pruning30_llama3.json"
multihop_mistral = "./cache/multihop_ent10_pruning30_mistral.json"
multihop_qwen = "./cache/multihop_ent10_pruning30_qwen.json"
rgb_llama3 = "./cache/rgb_ent10_pruning30_llama3.json"
rgb_mistral = "./cache/rgb_ent10_pruning30_mistral.json"
rgb_qwen = "./cache/rgb_ent10_pruning30_qwen.json"
dragonball_llama3 = "./cache/dragonball_llama3.json"
dragonball_mistral = "./cache/dragonball_mistral.json"
dragonball_qwen = "./cache/dragonball_qwen.json"
multihop_infer = "/home/yangxb/DepCache/depattn/log_retireve/multihop_inference_query_refine_ent10_pruning30.json"
multihop_com = "/home/yangxb/DepCache/depattn/log_retireve/multihop_comparison_query_refine_ent10_pruning30.json"
multihop_null = "/home/yangxb/DepCache/depattn/log_retireve/multihop_null_query_refine_ent10_pruning30.json"
multihop_temporal = "/home/yangxb/DepCache/depattn/log_retireve/multihop_temporal_query_refine_ent10_pruning30.json"
dragonball_summary = "/home/yangxb/DepCache/depattn/log_retireve/dragonball_Summary_Question_refine_ent10_pruning30.json"
dragonball_summarization = "/home/yangxb/DepCache/depattn/log_retireve/dragonball_Summarization_Question_refine_ent10_pruning30.json"
rgb_en = "/home/yangxb/DepCache/depattn/log_retireve/rgb_en_refine_ent10_pruning30.json"
rgb_int = (
    "/home/yangxb/DepCache/depattn/log_retireve/rgb_en_int_refine_ent10_pruning30.json"
)
rgb_fact = (
    "/home/yangxb/DepCache/depattn/log_retireve/rgb_en_fact_refine_ent10_pruning30.json"
)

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
    device=1,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_en, rgb_int, rgb_fact],
    num=-1,
    device=1,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_llama3,
    input_files=[rgb_int],
    num=-1,
    device=1,
    max_tokens=200,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_int],
    num=-1,
    device=1,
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
    input_files=[rgb_en, rgb_int, rgb_fact],
    num=-1,
    device=1,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[multihop_infer],
    num=-1,
    device=1,
    max_tokens=20,
    backend="huggingface",
)

run_baseline(
    model_name=base_llama3,
    input_files=[multihop_infer, multihop_com, multihop_null, multihop_temporal],
    num=-1,
    device=1,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[multihop_infer, multihop_com, multihop_null, multihop_temporal],
    num=-1,
    device=1,
    max_tokens=20,
    backend="huggingface",
)
run_baseline(
    model_name=base_llama3,
    input_files=[dragonball_summarization, dragonball_summary],
    num=-1,
    device=1,
    max_tokens=200,
    backend="huggingface",
)
run_baseline(
    model_name=base_mistral,
    input_files=[dragonball_summarization, dragonball_summary],
    num=-1,
    device=1,
    max_tokens=200,
    backend="huggingface",
)

# #################### llama3-8b
# run_baseline(
#     model_name=base_llama3,
#     input_file=rgb_llama3,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_llama3,
#     input_file=rgb_llama3,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_llama3,
#     input_file=rgb_llama3,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="vllm",
# )

# run_baseline(
#     model_name=base_llama3,
#     input_file=multihop_llama3,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_llama3,
#     input_file=multihop_llama3,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_llama3,
#     input_file=multihop_llama3,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="vllm",
# )


# #################### mistral-7b
# run_baseline(
#     model_name=base_mistral,
#     input_file=rgb_mistral,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_mistral,
#     input_file=rgb_mistral,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_mistral,
#     input_file=rgb_mistral,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="vllm",
# )

# run_baseline(
#     model_name=base_mistral,
#     input_file=multihop_mistral,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_mistral,
#     input_file=multihop_mistral,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_mistral,
#     input_file=multihop_mistral,
#     num=-1,
#     device=2,
#     max_tokens=1,
#     backend="vllm",
# )


# #################### qwen2.5-14b
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=rgb_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=rgb_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=rgb_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="vllm",
# )

# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=multihop_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=multihop_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=multihop_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="vllm",
# )

# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=dragonball_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=dragonball_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_qwen_14b,
#     input_file=dragonball_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="vllm",
# )

# #################### qwen2.5-32b
# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=rgb_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=rgb_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=rgb_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="vllm",
# )

# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=multihop_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=multihop_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=multihop_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="vllm",
# )

# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=dragonball_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang",
# )
# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=dragonball_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="sglang_depattn",
# )
# run_baseline(
#     model_name=base_qwen_32b,
#     input_file=dragonball_qwen,
#     num=-1,
#     device="1 2",
#     max_tokens=1,
#     backend="vllm",
# )
