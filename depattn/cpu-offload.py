import json
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
import third_party.sglang.python.sglang as sgl
from third_party.sglang.python.sglang.srt.openai_api.protocol import DepCacheInfo
from baseline import load_llm_sglang

####HUgging face 中 CPU推理速度的测量

llama_dragonball = "/home/lipz/rag-cache/depattn/cache/ragas/dragonball.json"
ft_mistral = "./model/Mistral-7B-Instruct-v0.3-2025-02-03_00-22-44/checkpoint-67"
ft_llama3 = "./model/Meta-Llama-3-8B-Instruct-2025-02-02_16-29-24/checkpoint-67"

tokenizer = AutoTokenizer.from_pretrained(ft_llama3)
model = AutoModelForCausalLM.from_pretrained(ft_llama3)


def test_cpu_prefill(file_path,model_path):

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    device = torch.device("cpu")
    model.to(device)
    total_prefill_time = 0

    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    length = len(data)

    for item in data:
        prompt = item["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt")
        start_time = time.time()
        output = model.forward(**inputs,past_key_values=None, output_hidden_states=True, output_attentions=True,return_dict = True,use_cache =True)
        end_time = time.time()
        prefill_time = end_time - start_time
        print(prefill_time)
        total_prefill_time = total_prefill_time + prefill_time
    
    print("cpu mean time :",total_prefill_time/length)
    


def test_gpu_prefill(file_path,model_path):

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path,device_map="auto")
    total_prefill_time = 0

    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    length = len(data)

    for item in data:
        prompt = item["prompt"]
        inputs = tokenizer(prompt, return_tensors="pt")
        start_time = time.time()
        inputs.to("cuda")
        output = model.forward(**inputs,past_key_values=None, output_hidden_states=True, output_attentions=True,return_dict = True)
        end_time = time.time()
        prefill_time = end_time - start_time
        total_prefill_time = total_prefill_time + prefill_time
        print(prefill_time)
    
    print("gpu mean time :",total_prefill_time/length)
    

def llm_generate_sglang_depattn(prompt, system, context, query, model):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": 20,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }

    depcache_info = DepCacheInfo(system=system, context=context, query=query)
    outputs = model.generate(
        prompt=prompt, sampling_params=sampling_params, depcache_info=depcache_info
    )
    print(outputs)
    print(type(outputs))
    return outputs.get("text", "").strip()

def use_sglang_cpu(prompt):
    server_args = ServerArgs(
        model_path=ft_llama3,
        port=31000,
        host="127.0.0.1",
        device="cpu",
        context_length=10000,  # 输入长度会超过默认值，需要设置
        log_level="info",
        disable_overlap_schedule=True,
    )
    model = sgl.Engine(server_args=server_args)
    tokenizer = None
    return model, tokenizer








if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(ft_llama3)
    model = AutoModelForCausalLM.from_pretrained(ft_llama3)
    device = torch.device("cpu")
    model.to(device)
    prompt = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference graph retrieval results that may help you in answering the user's question.\n\nHospital admission <-Prompted- Worsening symptoms\nAdmission records <-Signed- Dr. j. edwards -Signed-> Admission_records\nAdmission records <-Signed- Dr. j. edwards\nM. young -Was admitted to-> Richmond general hospital\nM. young -Was admitted on-> 28th february <-Stabilized condition is recorded on- M. young\nM. young -Stabilized condition is recorded on-> 28th february <-Was admitted on- M. young\nM. young -Resides in-> Richmond\nM. young -Was born in-> Richmond\nM. young -Was born in-> Richmond <-Resides in- M. young\nM. young -Pediatric examination confirmed-> Initial findings of respiratory distress\nM. young -Was admitted on-> 28th february\nM. young -Resides in-> Richmond <-Was born in- M. young\nM. young -Underwent-> Initial resuscitation\nM. young -Critical condition notice was given to-> Parents\nM. young -Was admitted on-> 28th february <-Was recorded on- M. young\nM. young -Was recorded on-> 28th february <-Was admitted on- M. young\nM. young -Has a physician's signature from-> Dr. jane doe\nM. young -Was admitted on-> 28th february <-Was on oxygen therapy on- M. young\nM. young -Stabilized condition is recorded on-> 28th february\nM. young -Is confirmed as having-> Neonatal pneumonia due to amniotic fluid aspiration\nM. young -Was diagnosed based on-> History of difficulty breathing and cyanosis\nM. young -Stabilized condition is recorded on-> 28th february <-Was on oxygen therapy on- M. young\nM. young -Was on oxygen therapy on-> 28th february <-Was admitted on- M. young\nM. young -Was on oxygen therapy on-> 28th february\nM. young -Was on oxygen therapy on-> 28th february <-Stabilized condition is recorded on- M. young\nM. young -Was recorded on-> 28th february <-Was on oxygen therapy on- M. young\nM. young -Was recorded on-> 28th february <-Stabilized condition is recorded on- M. young\nM. young -Was recorded on-> 28th february\nM. young -Stabilized condition is recorded on-> 28th february <-Was recorded on- M. young\nM. young -Requires-> Oxygen therapy, intravenous fluids, and antibiotics\nM. young -Was on oxygen therapy on-> 28th february <-Was recorded on- M. young\nM. young -Critical condition notice was given to-> Parents <-Lives with- X. price\nM. young -Consent for chest x-ray was obtained from-> Mother <-Has a historian- Z. walker\nRichmond general hospital <-Was admitted to- M. young\nRichmond general hospital <-Was admitted to- M. young -Was recorded on-> 28th february\nRichmond general hospital <-Was admitted to- M. young -Resides in-> Richmond\nRichmond general hospital <-Was admitted to- M. young -Was born in-> Richmond\nRichmond general hospital <-Was admitted to- M. young -Was admitted on-> 28th february\nRichmond general hospital <-Was admitted to- M. young -Stabilized condition is recorded on-> 28th february\nRichmond general hospital <-Was admitted to- M. young -Is aged-> 8 hours after birth\nRichmond general hospital <-Was admitted to- M. young -Underwent-> Initial resuscitation\nRichmond general hospital <-Was admitted to- M. young -Has a physician's signature from-> Dr. jane doe\nRichmond general hospital <-Was admitted to- M. young -Critical condition notice was given to-> Parents\nRichmond general hospital <-Was admitted to- M. young -Has no prior health issues-> As a newborn\nRichmond general hospital <-Was admitted to- M. young -Requires-> Oxygen therapy, intravenous fluids, and antibiotics\nRichmond general hospital <-Was admitted to- M. young -Was on oxygen therapy on-> 28th february\nRichmond general hospital <-Was admitted to- M. young -Has no history of-> Diseases or medications\nRichmond general hospital <-Was admitted to- M. young -Was born at-> 40 weeks of gestation\nRichmond general hospital <-Was admitted to- M. young -Pediatric examination confirmed-> Initial findings of respiratory distress\nRichmond general hospital <-Was admitted to- M. young -Was delivered via-> Normal vaginal delivery\nRichmond general hospital <-Was admitted to- M. young -Is confirmed as having-> Neonatal pneumonia due to amniotic fluid aspiration\nRichmond general hospital <-Was admitted to- M. young -Was diagnosed based on-> History of difficulty breathing and cyanosis\nRichmond general hospital <-Was admitted to- M. young -Is-> A female newborn\nRichmond general hospital <-Was admitted to- M. young -Consent for chest x-ray was obtained from-> Mother\nRichmond general hospital <-Was admitted to- M. young -Has not had-> Oral intake since birth\nRichmond general hospital <-Was admitted to- M. young <-Are a long-term order for- Iv antibiotics\nRichmond general hospital <-Was admitted to- M. young <-Is a long-term order for- Oxygen therapy\nRichmond general hospital <-Was admitted to- M. young -Has a chief complaint of-> Difficulty breathing and cyanosis\nRichmond general hospital <-Was admitted to- M. young -Has no urination or defecation noted-> Post-birth\nRichmond general hospital <-Was admitted to- M. young -Has healthy parents and no family history of-> Respiratory or genetic disorders\nRichmond general hospital <-Was admitted to- M. young -Displays main symptoms of-> Difficulty breathing and cyanosis\nRichmond general hospital <-Was admitted to- M. young -Exhibited-> Moist rales in the lungs\nRichmond general hospital <-Was admitted to- M. young -Blood gas analysis is ordered-> Every 4 hours\n<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: According to the hospitalization records of Richmond General Hospital, summarize the basic information of M. Young.<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>"
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs.to(device)
    start_time = time.time()
    output = model.forward(**inputs,past_key_values=None, output_hidden_states=True, output_attentions=True,return_dict = True,use_cache =True)
    #输出 past_key_value 时， use_cache 参数一定要设为True
    # past_key_values = output["past_key_values"]
    # print("past_key_values:", past_key_values)
    # print(output)
    end_time = time.time()
    print(end_time - start_time)
    # test_cpu_prefill(llama_dragonball,ft_llama3)
    # test_gpu_prefill(llama_dragonball,ft_llama3)





    