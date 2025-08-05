import os

# dataset
multihop_infer = "/home/yangxb/DepCache/depattn/log_retireve/multihop_inference_query_refine_ent10_pruning30.json"
multihop_com = "/home/yangxb/DepCache/depattn/log_retireve/multihop_comparison_query_refine_ent10_pruning30.json"
multihop_null = "/home/yangxb/DepCache/depattn/log_retireve/multihop_null_query_refine_ent10_pruning30.json"
multihop_temporal = "/home/yangxb/DepCache/depattn/log_retireve/multihop_temporal_query_refine_ent10_pruning30.json"

dragonball_summary = "/home/yangxb/DepCache/depattn/log_retireve/dragonball_Summary_Question_refine_ent10_pruning30.json"
dragonball_summarization = "/home/yangxb/DepCache/depattn/log_retireve/dragonball_Summarization_Question_refine_ent10_pruning30.json"

rgb_en = "/home/yangxb/DepCache/depattn/log_retireve/rgb_en_refine_ent10_pruning30.json"
rgb_fact = (
    "/home/yangxb/DepCache/depattn/log_retireve/rgb_en_fact_refine_ent10_pruning30.json"
)
rgb_int = (
    "/home/yangxb/DepCache/depattn/log_retireve/rgb_en_int_refine_ent10_pruning30.json"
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
    max_tokens=20,
    num=-1,
):

    if isinstance(device, str):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device.split())
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)

    for input_file in input_files:
        command = (
            f"python sparse_attn_streamingllm.py --model_name_or_path {model_name} "
            f"--data_file {input_file} "
            f"--enable_streaming --num {num} --max_gen_len {max_tokens} "
        )
        print("Running:", command)
        os.system(command)


run_baseline(
    model_name=base_llama3,
    input_files=[rgb_en, rgb_int, rgb_fact],
    num=-1,
    device=2,
    max_tokens=20,
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_en, rgb_int, rgb_fact],
    num=-1,
    device=2,
    max_tokens=20,
)
run_baseline(
    model_name=base_llama3,
    input_files=[rgb_int],
    num=-1,
    device=2,
    max_tokens=200,
)
run_baseline(
    model_name=base_mistral,
    input_files=[rgb_int],
    num=-1,
    device=2,
    max_tokens=200,
)

run_baseline(
    model_name=base_llama3,
    input_files=[multihop_infer],
    num=-1,
    device=2,
    max_tokens=20,
)
run_baseline(
    model_name=base_mistral,
    input_files=[multihop_infer],
    num=-1,
    device=2,
    max_tokens=20,
)

run_baseline(
    model_name=base_llama3,
    input_files=[dragonball_summarization, dragonball_summary],
    num=-1,
    device=1,
    max_tokens=200,
)
run_baseline(
    model_name=base_mistral,
    input_files=[dragonball_summarization, dragonball_summary],
    num=-1,
    device=1,
    max_tokens=200,
)
