import os

# dataset
# RGB
rgb_llama3_10_30 = (
    "../../depattn/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning30.json"
)
rgb_llama3_10_60 = (
    "../../depattn/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent10_pruning60.json"
)
rgb_llama3_20_60 = (
    "../../depattn/cache/perf/Llama3.1-8B-Instruct-hf/rgb_ent20_pruning60.json"
)

rgb_mistral_10_30 = (
    "../../depattn/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30.json"
)
rgb_mistral_10_60 = (
    "../../depattn/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning60.json"
)
rgb_mistral_20_60 = (
    "../../depattn/cache/perf/Mistral-7B-Instruct-v0.3/rgb_ent20_pruning60.json"
)

rgb_qwen_10_30 = (
    "../../depattn/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning30.json"
)
rgb_qwen_10_60 = (
    "../../depattn/cache/perf/Qwen2.5-32B-Instruct/rgb_ent10_pruning60.json"
)
rgb_qwen_20_60 = (
    "../../depattn/cache/perf/Qwen2.5-32B-Instruct/rgb_ent20_pruning60.json"
)

# Multihop
multihop_llama3_10_30 = (
    "../../depattn/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning30.json"
)
multihop_llama3_10_60 = (
    "../../depattn/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent10_pruning60.json"
)
multihop_llama3_20_60 = (
    "../../depattn/cache/perf/Llama3.1-8B-Instruct-hf/multihop_ent20_pruning60.json"
)

multihop_mistral_10_30 = (
    "../../depattn/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning30.json"
)
multihop_mistral_10_60 = (
    "../../depattn/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning60.json"
)
multihop_mistral_20_60 = (
    "../../depattn/cache/perf/Mistral-7B-Instruct-v0.3/multihop_ent20_pruning60.json"
)

multihop_qwen_10_30 = (
    "../../depattn/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning30.json"
)
multihop_qwen_10_60 = (
    "../../depattn/cache/perf/Qwen2.5-32B-Instruct/multihop_ent10_pruning60.json"
)
multihop_qwen_20_60 = (
    "../../depattn/cache/perf/Qwen2.5-32B-Instruct/multihop_ent20_pruning60.json"
)

# model
llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
qwen_7b = "/home/hdd/model/Qwen2.5-7B-Instruct"
qwen_14b = "/home/hdd/model/Qwen2.5-14B-Instruct"
qwen_32b = "/home/hdd/model/Qwen2.5-32B-Instruct"


def run_baseline(
    model_name,
    input_file,
    device,
):
    command = (
        f"python baseline.py --model {model_name} "
        f"--dataset {input_file} "
        f"--device {device}"
    )
    print("Running:", command)
    os.system(command)


def run_dep_generate(
    model_name,
    input_file,
    device,
):
    command = (
        f"python dep_generate.py --model {model_name} "
        f"--input_file {input_file} "
        f"--device {device}"
    )
    print("Running:", command)
    os.system(command)


def run_dep_generate_nokvcache(
    model_name,
    input_file,
    device,
):
    command = (
        f"python dep_generate_nokvcache.py --model {model_name} "
        f"--input_file {input_file} "
        f"--device {device}"
    )
    print("Running:", command)
    os.system(command)


########################################## llama3-8b
##################### RGB
run_baseline(model_name=llama3, input_file=rgb_llama3_10_30, device=1)
run_baseline(model_name=llama3, input_file=rgb_llama3_10_60, device=1)
run_baseline(model_name=llama3, input_file=rgb_llama3_20_60, device=1)

run_dep_generate(model_name=llama3, input_file=rgb_llama3_10_30, device=1)
run_dep_generate(model_name=llama3, input_file=rgb_llama3_10_60, device=1)
run_dep_generate(model_name=llama3, input_file=rgb_llama3_20_60, device=1)

run_dep_generate_nokvcache(model_name=llama3, input_file=rgb_llama3_10_30, device=1)
run_dep_generate_nokvcache(model_name=llama3, input_file=rgb_llama3_10_60, device=1)
run_dep_generate_nokvcache(model_name=llama3, input_file=rgb_llama3_20_60, device=1)

##################### Multihop
run_baseline(model_name=llama3, input_file=multihop_llama3_10_30, device=1)
run_baseline(model_name=llama3, input_file=multihop_llama3_10_60, device=1)
run_baseline(model_name=llama3, input_file=multihop_llama3_20_60, device=1)

run_dep_generate(model_name=llama3, input_file=multihop_llama3_10_30, device=1)
run_dep_generate(model_name=llama3, input_file=multihop_llama3_10_60, device=1)
run_dep_generate(model_name=llama3, input_file=multihop_llama3_20_60, device=1)

run_dep_generate_nokvcache(
    model_name=llama3, input_file=multihop_llama3_10_30, device=1
)
run_dep_generate_nokvcache(
    model_name=llama3, input_file=multihop_llama3_10_60, device=1
)
run_dep_generate_nokvcache(
    model_name=llama3, input_file=multihop_llama3_20_60, device=1
)


########################################## Mistral-7B
##################### RGB
run_baseline(model_name=mistral, input_file=rgb_mistral_10_30, device=1)
run_baseline(model_name=mistral, input_file=rgb_mistral_10_60, device=1)
run_baseline(model_name=mistral, input_file=rgb_mistral_20_60, device=1)

run_dep_generate(model_name=mistral, input_file=rgb_mistral_10_30, device=1)
run_dep_generate(model_name=mistral, input_file=rgb_mistral_10_60, device=1)
run_dep_generate(model_name=mistral, input_file=rgb_mistral_20_60, device=1)

run_dep_generate_nokvcache(model_name=mistral, input_file=rgb_mistral_10_30, device=1)
run_dep_generate_nokvcache(model_name=mistral, input_file=rgb_mistral_10_60, device=1)
run_dep_generate_nokvcache(model_name=mistral, input_file=rgb_mistral_20_60, device=1)

##################### Multihop
run_baseline(model_name=mistral, input_file=multihop_mistral_10_30, device=1)
run_baseline(model_name=mistral, input_file=multihop_mistral_10_60, device=1)
run_baseline(model_name=mistral, input_file=multihop_mistral_20_60, device=1)

run_dep_generate(model_name=mistral, input_file=multihop_mistral_10_30, device=1)
run_dep_generate(model_name=mistral, input_file=multihop_mistral_10_60, device=1)
run_dep_generate(model_name=mistral, input_file=multihop_mistral_20_60, device=1)

run_dep_generate_nokvcache(
    model_name=mistral, input_file=multihop_mistral_10_30, device=1
)
run_dep_generate_nokvcache(
    model_name=mistral, input_file=multihop_mistral_10_60, device=1
)
run_dep_generate_nokvcache(
    model_name=mistral, input_file=multihop_mistral_20_60, device=1
)

########################################## Qwen2.5-32B
##################### RGB
run_baseline(model_name=qwen_32b, input_file=rgb_qwen_10_30, device=1)
run_baseline(model_name=qwen_32b, input_file=rgb_qwen_10_60, device=1)
run_baseline(model_name=qwen_32b, input_file=rgb_qwen_20_60, device=1)

run_dep_generate(model_name=qwen_32b, input_file=rgb_qwen_10_30, device=1)
run_dep_generate(model_name=qwen_32b, input_file=rgb_qwen_10_60, device=1)
run_dep_generate(model_name=qwen_32b, input_file=rgb_qwen_20_60, device=1)

run_dep_generate_nokvcache(model_name=qwen_32b, input_file=rgb_qwen_10_30, device=1)
run_dep_generate_nokvcache(model_name=qwen_32b, input_file=rgb_qwen_10_60, device=1)
run_dep_generate_nokvcache(model_name=qwen_32b, input_file=rgb_qwen_20_60, device=1)

##################### Multihop
run_baseline(model_name=qwen_32b, input_file=multihop_qwen_10_30, device=1)
run_baseline(model_name=qwen_32b, input_file=multihop_qwen_10_60, device=1)
run_baseline(model_name=qwen_32b, input_file=multihop_qwen_20_60, device=1)

run_dep_generate(model_name=qwen_32b, input_file=multihop_qwen_10_30, device=1)
run_dep_generate(model_name=qwen_32b, input_file=multihop_qwen_10_60, device=1)
run_dep_generate(model_name=qwen_32b, input_file=multihop_qwen_20_60, device=1)

run_dep_generate_nokvcache(
    model_name=qwen_32b, input_file=multihop_qwen_10_30, device=1
)
run_dep_generate_nokvcache(
    model_name=qwen_32b, input_file=multihop_qwen_10_60, device=1
)
run_dep_generate_nokvcache(
    model_name=qwen_32b, input_file=multihop_qwen_20_60, device=1
)
