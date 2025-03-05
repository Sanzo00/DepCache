import json
import os
from experiment.accuracy.ragas_evaluate import Ragas_evaluator,set_llm_env
from utils import read_json
from baseline import *
llama_dragonball_path = "./cache/ragas/dragonball.json"
mistral_dragonball_path = "./cache/ragas/mistral_dragonball.json"

base_log = "./cache/ragas/llama_dragonball_baseline2.json"
dep_log = "./cache/ragas/llama_dragonball_dep2.json"

mistral_base_log = "./cache/ragas/mistral_dragonball_baseline.json"
mistral_dep_log = "./cache/ragas/mistral_dragonball_dep.json"


base_evaluate = "./cache/ragas/llama_dragonball_baseline_f12.json"
mistral_base_evaluate = "./cache/ragas/mistral_dragonball_baseline_f1.json"
dep_evaluate = "./cache/ragas/llama_dragonball_dep_f12.json"
mistral_dep_evaluate = "./cache/ragas/mistral_dragonball_dep_f1.json"

ft_mistral = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"
ft_llama3 = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"

llm = "llama3.1:70b"
set_llm_env(llm)

def run_model_generate(
    model_name,
    generate_name="dep_prompt_generate",
    mode="dep_prompt_generate",
    input_files=[mistral_dragonball_path],
    log_file = dep_log
):
    for input_file in input_files:
        command = (
            f"python {generate_name}.py --model_name {model_name} "
            f"--mode {mode} --input_file {input_file} --log_file {dep_log} --device 0"
        )
        print("Running:", command)
        os.system(command)




####baseline 
def generate_baseline(data_file,log_file, backend, model):
    data = read_json(file_path=data_file)
    model_name = model.split("/")[-1]
    model, tokenizer = load_llm(model)
    data = graphrag(
        data, model_name, log_file, backend, model=model, tokenizer=tokenizer
    )
# /home/hdd/model/Meta-Llama-3-8B-Instruct
# /home/hdd/model/Mistral-7B-Instruct-v0.3 
# generate_baseline(mistral_dragonball_path,mistral_base_log,"transformer","/home/hdd/model/Mistral-7B-Instruct-v0.3")



####dep
# run_model_generate(
#     ft_mistral,
#     "dep_prompt_generate",
#     "dep_prompt_generate_new",
#     [mistral_dragonball_path],
#     mistral_dep_log
# )


####evalute


def run_ragas_evaluate(llm:str,mode:str,file_path,output_path):
    ragas = Ragas_evaluator(llm,mode)
    ragas.evaluate(file_path=file_path,output_path=output_path)



##base evalue
run_ragas_evaluate(os.environ["LLM_MODEL"],"f1",mistral_base_log,mistral_base_evaluate)
# ####dep evalue
# run_ragas_evaluate(os.environ["LLM_MODEL"],"f1",dep_log,dep_evaluate)


#calculate f1 mean

# Ragas_evaluator.remain_only(mistral_base_evaluate)

print("Baseline:",Ragas_evaluator.f1_mean(mistral_base_evaluate))
# print("Depatten:",Ragas_evaluator.f1_mean(base_evaluate))
