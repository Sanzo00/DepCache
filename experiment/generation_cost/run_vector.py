import os

# dataset
rgb = "/home/yangxb/DepCache/experiment/generation_cost/log/retrieve_vector/rgb_vector_top5_num-1.json"
multihop = "/home/yangxb/DepCache/experiment/generation_cost/log/retrieve_vector/multihop_vector_top5_num-1.json"
dragonball = "/home/yangxb/DepCache/experiment/generation_cost/log/retrieve_vector/dragonball_vector_top5_num-1.json"

# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_7b = "/home/hdd/model/Qwen2.5-7B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"


def run_vector_generate(
    model_name,
    input_files,
    device,
    log_file,
    max_tokens=1,
    num=-1,
    top=5,
):

    if isinstance(device, str):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device.split())
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)

    for input_file in input_files:
        command = (
            f"python generate_vector.py --model {model_name} "
            f"--input_file {input_file} --log_file {log_file} "
            f"--device {device} --num {num} --max_tokens {max_tokens} --top {top}"
        )
        print("Running:", command)
        os.system(command)


################### llama3-8b
run_vector_generate(
    model_name=llama3,
    input_files=[rgb],
    device="1",
    log_file="generate_vector",
    max_tokens=1,
    num=50,
    top=5,
)

run_vector_generate(
    model_name=llama3,
    input_files=[multihop],
    device="1",
    log_file="generate_vector",
    max_tokens=1,
    num=50,
    top=5,
)

run_vector_generate(
    model_name=llama3,
    input_files=[dragonball],
    device="1",
    log_file="generate_vector",
    max_tokens=1,
    num=50,
    top=5,
)


#################### qwen-32b
run_vector_generate(
    model_name=qwen_32b,
    input_files=[rgb],
    device="1 2",
    log_file="generate_vector",
    max_tokens=1,
    num=50,
    top=5,
)

run_vector_generate(
    model_name=qwen_32b,
    input_files=[multihop],
    device="1 2",
    log_file="generate_vector",
    max_tokens=1,
    num=50,
    top=5,
)

run_vector_generate(
    model_name=qwen_32b,
    input_files=[dragonball],
    device="1 2",
    log_file="generate_vector",
    max_tokens=1,
    num=50,
    top=5,
)
