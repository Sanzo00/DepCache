import json
import os

from depattn.baseline import graphrag, load_llm
from experiment.accuracy.ragas_evaluate import Ragas_evaluator, set_llm_env
from utils import read_json

llama_dragonball_path = "./cache/ragas/dragonball.json"
mistral_dragonball_path = "./cache/ragas/mistral_dragonball.json"


base_evaluate = "./cache/ragas/llama_dragonball_baseline_f12.json"
mistral_base_evaluate = "./cache/ragas/mistral_dragonball_baseline_f1.json"
dep_evaluate = "./cache/ragas/llama_dragonball_dep_f12.json"
mistral_dep_evaluate = "./cache/ragas/mistral_dragonball_dep_f1.json"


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


base_mistral = "/home/hdd/model/Mistral-7B-Instruct-v0.3"
base_llama3 = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
ft_mistral = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"
ft_llama3 = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"


###################### generate sumary dataset answer
# generate_baseline(data_file=mistral_dragonball_path, log_file=mistral_base_log, backend="huggingface", model=base_mistral)


# generate_depattn(model_name=ft_mistral, mode="dep_prompt_generate_new", input_files=[mistral_dragonball_path],log_file=mistral_dep_log)
#######################################################


###################### evalute
def run_ragas_evaluate(llm: str, mode: str, file_path, output_path):
    ragas = Ragas_evaluator(llm, mode)
    ragas.evaluate(file_path=file_path, output_path=output_path)


base_log = "./cache/ragas/llama_dragonball_baseline2.json"
dep_log = "./cache/ragas/llama_dragonball_dep2.json"

mistral_base_log = "./cache/ragas/mistral_dragonball_baseline.json"
mistral_dep_log = "./cache/ragas/mistral_dragonball_dep.json"


run_ragas_evaluate("ollama", "f1", mistral_base_log, mistral_base_evaluate)
run_ragas_evaluate("ollama", "f1", dep_log, dep_evaluate)


# calculate f1 mean
# Ragas_evaluator.remain_only(mistral_base_evaluate)

print("Baseline:", Ragas_evaluator.f1_mean(mistral_base_evaluate))
# print("Depatten:",Ragas_evaluator.f1_mean(base_evaluate))
#######################################################
