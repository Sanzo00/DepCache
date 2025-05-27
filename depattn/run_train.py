import os


def run_model(script_names):

    for script_name in script_names:
        command = f"bash train_scripts/{script_name}.sh > {script_name}.log"
        print("Running:", command)
        os.system(command)


run_model(
    [
        "dep_llama3",
        "dep_mistral",
        # "dep_llama3_inst_prompt",
        # "dep_llama3_inst_prompt_new",
        # "dep_llama3_inst",
        # "dep_mistral_inst_prompt",
        # "dep_mistral_inst_prompt_new",
        # "dep_mistral_inst",
    ]
)
