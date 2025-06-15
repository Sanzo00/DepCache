import os

rgb_llama_base_en = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct/rgb_en_refine_ent10_pruning30_huggingface_2025-06-07_14-45-34.json"
rgb_llama_base_int = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct/rgb_en_int_refine_ent10_pruning30_huggingface_2025-06-07_14-53-02.json"
rgb_llama_base_fact = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct/rgb_en_fact_refine_ent10_pruning30_huggingface_2025-06-07_14-56-22.json"
rgb_llama_dep_en = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/rgb_en_refine_ent10_pruning30_llama3_block_system_2025-06-07_14-50-22.json"
rgb_llama_dep_int = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/rgb_en_int_refine_ent10_pruning30_llama3_block_system_2025-06-07_14-55-37.json"
rgb_llama_dep_fact = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/rgb_en_fact_refine_ent10_pruning30_llama3_block_system_2025-06-07_14-57-53.json"

rgb_mistral_base_en = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3/rgb_en_refine_ent10_pruning30_huggingface_2025-06-07_14-59-04.json"
rgb_mistral_base_int = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3/rgb_en_int_refine_ent10_pruning30_huggingface_2025-06-07_15-07-47.json"
rgb_mistral_base_fact = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3/rgb_en_fact_refine_ent10_pruning30_huggingface_2025-06-07_15-11-28.json"
rgb_mistral_dep_en = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/rgb_en_refine_ent10_pruning30_mistral_block_system_2025-06-07_14-59-48.json"
rgb_mistral_dep_int = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/rgb_en_int_refine_ent10_pruning30_mistral_block_system_2025-06-07_15-06-10.json"
rgb_mistral_dep_fact = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/rgb_en_fact_refine_ent10_pruning30_mistral_block_system_2025-06-07_15-08-47.json"


multihop_llama_base_infer = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct/multihop_inference_query_refine_ent10_pruning30_huggingface_2025-06-05_19-49-04.json"
multihop_llama_dep_infer = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/multihop_inference_query_refine_ent10_pruning30_llama3_block_system_2025-06-05_23-55-14.json"

multihop_mistral_base_infer = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3/multihop_inference_query_refine_ent10_pruning30_huggingface_2025-06-05_19-59-46.json"
multihop_mistral_dep_infer = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/multihop_inference_query_refine_ent10_pruning30_mistral_block_system_2025-06-06_00-22-17.json"

dragonball_llama_base_summary = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct/dragonball_Summary_Question_refine_ent10_pruning30_huggingface_2025-06-07_17-21-43.json"
dragonball_llama_base_summarization = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct/dragonball_Summarization_Question_refine_ent10_pruning30_huggingface_2025-06-07_17-13-48.json"
dragonball_llama_dep_summary = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/dragonball_Summary_Question_refine_ent10_pruning30_llama3_block_system_2025-06-07_15-50-52.json"
dragonball_llama_dep_summarization = "/home/yangxb/DepCache/depattn/log/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/dragonball_Summarization_Question_refine_ent10_pruning30_llama3_block_system_2025-06-07_16-03-07.json"

dragonball_mistral_base_summary = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3/dragonball_Summary_Question_refine_ent10_pruning30_huggingface_2025-06-07_16-21-48.json"
dragonball_mistral_base_summarization = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3/dragonball_Summarization_Question_refine_ent10_pruning30_huggingface_2025-06-07_16-10-42.json"
dragonball_mistral_dep_summary = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/dragonball_Summary_Question_refine_ent10_pruning30_mistral_block_system_2025-06-07_16-06-42.json"
dragonball_mistral_dep_summarization = "/home/yangxb/DepCache/depattn/log/Mistral-7B-Instruct-v0.3-2025-02-02_22-05-20/dragonball_Summarization_Question_refine_ent10_pruning30_mistral_block_system_2025-06-07_16-35-19.json"


def run_simple(
    input_file,
    nums=[100, 200, 300, 400],
):
    for num in nums:
        if isinstance(input_file, list):
            input_files_str = " ".join(input_file)
        else:
            input_files_str = input_file

        command = (
            f"python simple_question.py --input_file {input_files_str} --num {num} "
        )
        print("Running:", command)
        os.system(command)


# #################### rgb
# run_simple(
#     input_file=[
#         rgb_llama_base_en,
#         rgb_llama_base_int,
#         rgb_llama_base_fact,
#     ],
#     nums=[100, 200, 300, 400],
# )
# run_simple(
#     input_file=[
#         rgb_llama_dep_en,
#         # rgb_llama_dep_int,
#         # rgb_llama_dep_fact,
#     ],
#     nums=[300],
# )
# run_simple(
#     input_file=[
#         rgb_mistral_base_en,
#         rgb_mistral_base_int,
#         rgb_mistral_base_fact,
#     ],
#     nums=[100, 200, 300, 400],
# )
run_simple(
    input_file=[
        rgb_mistral_dep_en,
        # rgb_mistral_dep_int,
        # rgb_mistral_dep_fact,
    ],
    nums=[100, 200],
)

# #################### multihop
# run_simple(
#     input_file=[
#         multihop_llama_base_infer,
#     ],
#     nums=[100, 200, 300, 400],
# )
# run_simple(
#     input_file=[
#         multihop_llama_dep_infer,
#     ],
#     nums=[100, 200, 300, 400],
# )
# run_simple(
#     input_file=[
#         multihop_mistral_base_infer,
#     ],
#     nums=[100, 200, 300, 400],
# )
# run_simple(
#     input_file=[
#         multihop_mistral_dep_infer,
#     ],
#     nums=[100, 200, 300, 400],
# )

# #################### dragonball
# run_simple(
#     input_file=[
#         dragonball_llama_base_summary,
#         dragonball_llama_base_summarization,
#     ],
#     nums=[100, 200, 300, 400],
# )
# run_simple(
#     input_file=[
#         dragonball_llama_dep_summary,
#         dragonball_llama_dep_summarization,
#     ],
#     nums=[100, 200, 300, 400],
# )
# run_simple(
#     input_file=[
#         dragonball_mistral_base_summary,
#         dragonball_mistral_base_summarization,
#     ],
#     nums=[100, 200, 300, 400],
# )
# run_simple(
#     input_file=[
#         dragonball_mistral_dep_summary,
#         dragonball_mistral_dep_summarization,
#     ],
#     nums=[100, 200, 300, 400],
# )
