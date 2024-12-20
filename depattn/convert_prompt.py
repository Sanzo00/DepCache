from utils import read_json, save_to_json

from depattn.prompt_template import (llama_preamble, llama_query,
                                     qwen_preamble, qwen_query,
                                     mistral_preamble, mistral_query)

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

    gpt_prompt_file = './cache/gpt/tqa_ent10_pruning30_gpt.json0-10000_known'

    gpt_data = read_json(gpt_prompt_file)

    model_list = ['mistral', 'qwen', 'llama3', 'llama3.1']

    for model in model_list:

        output_prompt_file = f'./cache/tqa_ent10_pruning30_{model}_known.json'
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

            question = item['question']
            knowledge_sequences_str = item['context_str']
            item['preamble'] = preamble
            item['query'] = query.format(question=question)
            prompt = preamble + knowledge_sequences_str + item['query']
            item['prompt'] = prompt
            data.append(item)

        save_to_json(output_prompt_file, data)
