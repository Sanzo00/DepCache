import os

multihop_llama3 = "./cache/multihop_ent10_pruning30_llama3_0-200.json"
multihop_mistral = "./cache/multihop_ent10_pruning30_mistral_0-200.json"
rgb_llama3 = "./cache/rgb_ent10_pruning30_llama3_0-300.json"
rgb_mistral = "./cache/rgb_ent10_pruning30_mistral_0-300.json"


def run_baseline(
    model_name,
    backend="sglang_depattn",
    dataset="rgb",
    device="2",
    num="50",
):

    # TODO: 使用  --inpug_file  输入数据集
    command = (
        f"python baseline.py --model {model_name} "
        f"--backend {backend} --dataset {dataset} --device {device} --num {num}"
    )
    print("Running:", command)
    os.system(command)


base_model_name = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
# run_baseline(model_name=base_model_name, backend='sglang', num=10, device=2)

# "dep_prompt_generate",
ft_model_name = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_14-37-02/checkpoint-67"
run_baseline(model_name=ft_model_name, backend="sglang_depattn", num=10, device=2)
# model_name = "./model/Mistral-7B-Instruct-v0.3-2025-02-02_20-11-29/checkpoint-67"

# "dep_prompt_generate_new",
# ft_model_name = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"
# model_name = "./model/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/checkpoint-67"


# "dep_generate_new"
# ft_model_name = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"
# model_name = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_18-19-46/checkpoint-67"
