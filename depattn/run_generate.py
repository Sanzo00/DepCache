import os

# multihop input file
multihop_llama3 = "./cache/multihop_ent10_pruning30_llama3_0-200.json"
multihop_mistral = "./cache/multihop_ent10_pruning30_mistral_0-200.json"
# multihop_llama3="./cache/Meta-Llama-3-8B-Instruct/multihop_ent10_pruning30_gpt.json_0-200"
# multihop_mistral="./cache/Mistral-7B-Instruct-v0.3/multihop_ent10_pruning30_gpt.json_0-200"

# rgb input file
# rgb_llama3="./cache/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30_gpt.json_0-300"
# rgb_mistral="./cache/Mistral-7B-Instruct-v0.3/rgb_ent10_pruning30_gpt.json_0-300"

rgb_llama3 = "./cache/rgb_ent10_pruning30_llama3_0-300.json"
rgb_mistral = "./cache/rgb_ent10_pruning30_mistral_0-300.json"


def run_model_generate(
    model_name,
    generate_name="dep_prompt_generate",
    mode="dep_prompt_generate_new",
    input_files=[rgb_llama3, multihop_llama3],
    device="2",
):

    for input_file in input_files:
        command = (
            f"python {generate_name}.py --model_name {model_name} "
            f"--mode {mode} --input_file {input_file} --device {device}"
        )
        print("Running:", command)
        # os.system(command)


model_name = "./model/Meta-Llama-3-8B-Instruct-2025-05-26_14-58-40/checkpoint-69"
run_model_generate(
    model_name,
    "generate",
    "block_system",
    [rgb_llama3, multihop_llama3],
)

model_name = "./model/Mistral-7B-Instruct-v0.3-2025-05-26_16-40-59/checkpoint-69"
run_model_generate(
    model_name,
    "generate",
    "block_system",
    [rgb_mistral, multihop_mistral],
)


# # bash train_scripts/dep_llama3_inst_prompt.sh > dep_llama3_inst_prompt.log
# # sleep 60
# # ./model/Meta-Llama-3-8B-Instruct-2025-02-02_14-37-02/checkpoint-67
# model_name = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_14-37-02/checkpoint-67"
# run_model_generate(
#     model_name,
#     "dep_prompt_generate",
#     "dep_prompt_generate",
#     [rgb_llama3, multihop_llama3],
# )


# # bash train_scripts/dep_llama3_inst_prompt_new.sh > dep_llama3_inst_prompt_new.log
# # sleep 60
# # ./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67

# model_name = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"
# run_model_generate(
#     model_name,
#     "dep_prompt_generate",
#     "dep_prompt_generate_new",
#     [rgb_llama3, multihop_llama3],
#     device=2,
# )


# # bash train_scripts/dep_mistral_inst_prompt.sh > dep_mistral_inst_prompt.log
# # ./model/Mistral-7B-Instruct-v0.3-2025-02-02_20-11-29/checkpoint-67
# # sleep 60

# model_name = "./model/Mistral-7B-Instruct-v0.3-2025-02-02_20-11-29/checkpoint-67"
# run_model_generate(
#     model_name,
#     "dep_prompt_generate",
#     "dep_prompt_generate",
#     [rgb_mistral, multihop_mistral],
# )


# # bash train_scripts/dep_mistral_inst_prompt_new.sh > dep_mistral_inst_prompt_new.log
# # ./model/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/checkpoint-67
# # sleep 60
# model_name = "./model/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/checkpoint-67"
# run_model_generate(
#     model_name,
#     "dep_prompt_generate",
#     "dep_prompt_generate_new",
#     [rgb_mistral, multihop_mistral],
# )


# # bash train_scripts/dep_mistral_inst.sh > dep_mistral_inst.log
# # sleep 60
# # ./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67
# model_name = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"
# run_model_generate(
#     model_name, "dep_generate", "dep_generate_new", [rgb_mistral, multihop_mistral]
# )


# # bash train_scripts/dep_llama3_inst.sh > dep_llama3_inst.log
# # sleep 60
# # ./model/Meta-Llama-3-8B-Instruct-2025-02-02_18-19-46/checkpoint-67
# model_name = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_18-19-46/checkpoint-67"
# run_model_generate(
#     model_name, "dep_generate", "dep_generate_new", [rgb_llama3, multihop_llama3]
# )
