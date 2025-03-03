import os
from experiment.accuracy.ragas_evaluate import Ragas_evaluator
from baseline import *
dragonball_path = "./cache/ragas/dragonball.json"

base_log = "./cache/ragas/dragonball_baseline.json"
dep_log = "./cache/ragas/dragonball_dep.json"

base_evaluate = "./cache/ragas/dragonball_baseline_f1.json"
dep_evaluate = "./cache/ragas/dragonball_dep_f1.json"

llm = "gpt-4o"
if "gpt" in llm.lower():
    os.environ["OPENAI_API_KEY"] = "sk-6jOxYQjNjn9E1FMb9KlGo18gAWrWqfetKnUzQ4O6F5d7t23P"
    os.environ["OPENAI_API_BASE"] = "https://api.aigc798.com/v1/"
elif "deepseek" in llm.lower():
    os.environ["OPENAI_API_KEY"] = "sk-c5d7e9a460ef4747ba90fd586391efd3"
    os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com/v1"
else:
    os.environ["OPENAI_API_KEY"] = "ollama"
    os.environ["OPENAI_API_BASE"] = "http://localhost:11434/v1"


def run_model_generate(
    model_name,
    generate_name="dep_prompt_generate",
    mode="dep_prompt_generate",
    input_files=[dragonball_path],
):
    for input_file in input_files:
        command = (
            f"python {generate_name}.py --model_name {model_name} "
            f"--mode {mode} --input_file {input_file} --log_file {base_log} --device 0"
        )
        print("Running:", command)
        os.system(command)




####baseline 
def generate_baseline(data_file,log_file, backend, model):
    data = read_json(file_path=data_file)
    model_name = args.model.split("/")[-1]
    model, tokenizer = load_llm(model)
    data = graphrag(
        data, model_name, log_file, backend, model=model, tokenizer=tokenizer
    )


generate_baseline(dragonball_path,base_log,"transformer","/home/hdd/model/Meta-Llama-3-8B-Instruct")



####dep
model_name = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"
run_model_generate(
    model_name,
    "dep_prompt_generate",
    "dep_prompt_generate_new",
    [dragonball_path],
)


####evalute


def run_ragas_evaluate(llm:str,mode:str,file_path,out_path):
    ragas = Ragas_evaluator(llm,mode)
    ragas.evaluate(file_path=file_path,out_path=out_path)



####base evalue
run_ragas_evaluate(llm,"f1",base_log,base_evaluate)
####dep evalue
run_ragas_evaluate(llm,"f1",dep_log,dep_evaluate)