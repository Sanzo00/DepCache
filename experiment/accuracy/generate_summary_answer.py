import json
import os

from depattn.baseline import graphrag, load_llm
from depattn.prompt_template import mistral_preamble, mistral_query
from experiment.accuracy.ragas_evaluate import Ragas_evaluator
from utils import read_json, save_to_json


def convert_dragonball_dataset_from_ccy(
    input_path="/home/chency/NeutronRAG/neutronrag/results/response/dragonball/graphrag/2hop_30limit_2024-11-28_08-29-59.json",
    output_path="/home/lipz/rag-cache/depattn/cache/ragas/mistral_dragonball.json",
):
    # 读取数据
    with open(input_path, "r") as file:
        data = json.load(file)

    # 遍历数据并处理
    for item in data:
        context = []
        context_str = ""
        retrieval_result = item["retrieve_results"]
        for key, value in retrieval_result.items():
            context.append(value)
            for seq in value:
                context_str = context_str + seq + "\n"

        # 更新条目中的字段
        item["context"] = context
        item["context_str"] = context_str
        item["question"] = item["query"]
        item["preamble"] = mistral_preamble  # 使用类变量
        item["query"] = mistral_query.format(question=item["question"])  # 使用类变量
        item["prompt"] = item["preamble"] + item["context_str"] + item["query"]

        # 删除不需要的字段
        del item["retrieve_results"]
        del item["evidences"]
        del item["evidences_triplets"]
        del item["time_info"]

    save_to_json(output_path, data)

    print(f"Data has been updated and saved to {output_path}")


def generate_depattn(
    model_name,
    mode="dep_prompt_generate_new",
    input_files=[],
    log_file=None,
):
    for input_file in input_files:
        command = (
            f"python dep_prompt_generate.py --model_name {model_name} "
            f"--mode {mode} --input_file {input_file} --log_file {log_file} --device 0"
        )
        print("Running:", command)
        os.system(command)


def generate_baseline(data_file, log_file, backend, model):
    data = read_json(file_path=data_file)
    model_name = model.split("/")[-1]
    model, tokenizer = load_llm(model)
    data = graphrag(
        data, model_name, log_file, backend, model=model, tokenizer=tokenizer
    )


if __name__ == "__main__":

    # step1: prepare the dragonball dataset
    convert_dragonball_dataset_from_ccy()

    # step2: generate dataset answser
    llama_dragonball_path = "./cache/ragas/dragonball.json"
    mistral_dragonball_path = "./cache/ragas/mistral_dragonball.json"

    mistral_base_log = "./cache/ragas/mistral_dragonball_baseline.json"
    mistral_dep_log = "./cache/ragas/mistral_dragonball_dep.json"

    base_mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
    base_llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
    ft_mistral = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"
    ft_llama3 = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"

    ###################### generate sumary dataset answer
    generate_baseline(
        data_file=mistral_dragonball_path,
        log_file=mistral_base_log,
        backend="huggingface",
        model=base_mistral,
    )

    generate_depattn(
        model_name=ft_mistral,
        mode="dep_prompt_generate_new",
        input_files=[mistral_dragonball_path],
        log_file=mistral_dep_log,
    )
    #######################################################

    base_evaluate = "./cache/ragas/llama_dragonball_baseline_f12.json"
    mistral_base_evaluate = "./cache/ragas/mistral_dragonball_baseline_f1.json"
    dep_evaluate = "./cache/ragas/llama_dragonball_dep_f12.json"
    mistral_dep_evaluate = "./cache/ragas/mistral_dragonball_dep_f1.json"

    ###################### evalute
    def run_ragas_evaluate(llm: str, mode: str, file_path, output_path):
        ragas = Ragas_evaluator(llm, mode)
        ragas.evaluate(file_path=file_path, output_path=output_path)

    base_log = "./cache/ragas/llama_dragonball_baseline2.json"
    dep_log = "./cache/ragas/llama_dragonball_dep2.json"

    run_ragas_evaluate("ollama", "f1", mistral_base_log, mistral_base_evaluate)
    run_ragas_evaluate("ollama", "f1", dep_log, dep_evaluate)

    # calculate f1 mean
    # Ragas_evaluator.remain_only(mistral_base_evaluate)

    print("Baseline:", Ragas_evaluator.f1_mean(mistral_base_evaluate))
    # print("Depatten:",Ragas_evaluator.f1_mean(base_evaluate))
    #######################################################
