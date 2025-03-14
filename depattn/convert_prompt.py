import argparse

from depattn.prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)
from utils import read_json, save_to_json

if __name__ == "__main__":
    # # 输入和输出 JSON 文件路径
    # output_json_path_mistral = "./cache/Mistral-7B-Instruct-v0.3/tqa_ent10_pruning6000_gpt.json_0-6000_known"
    # output_json_path_qwen = "./cache/Qwen2.5-7B-Instruct/tqa_ent10_pruning6000_gpt.json_0-6000_known"

    # # Mistral 模板
    # replace_template("mistral", tqa_known_path, output_json_path_mistral)
    # print("Mistral 模板替换完成。")

    # # Qwen 模板
    # replace_template("qwen", tqa_known_path, output_json_path_qwen)
    # print("Qwen 模板替换完成。")

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=str, required=True, help="dataset name.")
    parser.add_argument(
        "--mode", type=str, default="QA", help="query type (QA or summary)."
    )

    args = parser.parse_args()

    print(args)

    from utils import file_exist

    gpt_prompt_file = args.input
    file_exist(gpt_prompt_file)

    gpt_data = read_json(gpt_prompt_file)

    model_list = ["mistral", "qwen", "llama3", "llama3.1"]

    for model in model_list:
        output_prompt_file = gpt_prompt_file[:-5] + "_" + model + ".json"
        data = []
        for item in gpt_data:

            if "llama" in model.lower():
                preamble = llama_preamble
                query = llama_query
            elif "mistral" in model.lower():
                preamble = mistral_preamble
                query = mistral_query
            elif "qwen" in model.lower():
                preamble = qwen_preamble
                query = qwen_query
            else:
                raise NotImplementedError

            question = item["question"]
            context = item["context"]
            context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
            item["preamble"] = preamble

            query_ = query.format(question=question)

            # if args.mode == "summary":
            #     query_ = query_.replace(
            #         " Answer directly without explanation and keep the response short and direct.",
            #         " Answer directly without explanation and keep the response direct.",
            #     )

            item["query"] = query_
            prompt = preamble + context_str + query_
            item["prompt"] = prompt
            if "generated" not in item:
                item["generated"] = "generated"
            data.append(item)

        save_to_json(output_prompt_file, data)


# python convert_prompt.py --input ./cache/ragas/dragonball.json --mode summary
# python convert_prompt.py --input ./cache/ragas/dragonball.json --mode QA
