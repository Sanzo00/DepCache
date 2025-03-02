# from llama_index.core.utils import print_text
import argparse
import asyncio
import json
import logging
import random  # noqa
import time
from tqdm import tqdm

from langchain_openai import ChatOpenAI,OpenAI
import torch

# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)

# from transformers.cache_utils import DynamicCache
# from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (  # LlamaRotaryEmbedding, LlamaConfig,
    LlamaForCausalLM,
)

# from sklearn.model_selection import train_test_split
import sys
import os
from utils import checkanswer, get_accuracy

sys.path.append(".")

import numpy as np
from prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)
from ragas import evaluate
from ragas.metrics import *
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._factual_correctness import FactualCorrectness
from ragas import SingleTurnSample
from ragas.metrics import AspectCritic
from ragas.llms import LangchainLLMWrapper
from utils import create_dir, file_exist, get_date_now, read_json, save_to_json
# client = OpenAI(api_key="sk-c5d7e9a460ef4747ba90fd586391efd3", base_url="https://api.deepseek.com/v1")
# messages = [{"role": "user", "content": "9.11 and 9.8, which is greater?"}]
# response = client.chat.completions.create(
#     model="deepseek-reasoner",
#     messages=messages
# )

# reasoning_content = response.choices[0].message.reasoning_content
# content = response.choices[0].message.content
# print(content)

os.environ["OPENAI_API_KEY"] = "sk-oh5cYfLI9kdPcnqZlfnx7zQot9rgPd4jSYlut9YYHrpdKqsR"
os.environ["OPENAI_API_BASE"] = "https://gitaigc.com/v1"
    # url: http://localhost:11434/v1
    # key: ollama


async def  ragas_test():
    test_data = {
    "user_input": "summarise given text\nThe company reported an 8% rise in Q3 2024, driven by strong performance in the Asian market. Sales in this region have significantly contributed to the overall growth. Analysts attribute this success to strategic marketing and product localization. The positive trend in the Asian market is expected to continue into the next quarter.",
    "response": "The company experienced an 8% increase in Q3 2024, largely due to effective marketing strategies and product adaptation, with expectations of continued growth in the coming quarter.",
}
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="llama3:8b"))
    metric = AspectCritic(name="summary_accuracy",llm=evaluator_llm, definition="Verify if the summary is accurate.")
    sample = SingleTurnSample(**test_data)
    result = await metric.single_turn_ascore(sample)
    
    # Output the evaluation result
    print(f"Summary accuracy score: {result}")

def process_summary_query(file_path = "dragonball.json"):
    with open(file_path, 'r') as file:
        data = json.load(file)



def ragas_evaluate(file_path="/home/lipz/rag-cache/depattn/dragonball_dep.json", mode="f1"):
    # 初始化 FactualCorrectness 评分器
    scorer = FactualCorrectness(mode=mode, atomicity="high", coverage="high")
    
    # 初始化 LLM
    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    
    # 读取输入文件
    with open(file_path, 'r') as file:
        data = json.load(file)
    
    # 打开输出文件准备写入
    output_file_path = "dragonball_llama3.1_depgpt_f1.json"
    
    # 使用 tqdm 包装 data，显示进度条
    with open(output_file_path, 'w', encoding='utf-8') as outfile:  # 打开输出文件进行写入
        outfile.write("[\n")  # 文件开头先写入 [
        
        for idx, item in enumerate(tqdm(data, desc="Evaluating", unit="item")):  # 进度条的设置
            try:
                response = item["generate"]
                response = response.rstrip("\n<|eot_id|>")  # 去掉多余的部分
                answer = item["answer"]
                
                # 创建 SingleTurnSample 并赋值
                sample_item = SingleTurnSample()
                sample_item.response = response
                sample_item.reference = answer
                
                # 设置评分器的 LLM
                scorer.llm = evaluator_llm
                
                # 计算分数
                score = asyncio.run(scorer.single_turn_ascore(sample_item))
                
                # 将计算的分数添加到条目中
                item["score"] = score
                
                # 将当前条目写入到输出文件中
                json.dump(item, outfile, ensure_ascii=False, indent=4)
                
                # 如果不是最后一个条目，写入逗号
                if idx < len(data) - 1:
                    outfile.write(",\n")
                else:
                    outfile.write("\n")  # 最后一个条目后不加逗号

            except Exception as e:
                # 如果出错，记录错误信息并跳过当前项
                print(f"Error processing item: {item['id']}, Error: {e}")
                continue

        outfile.write("]")



def transfer_summary(inpit_path = "/home/chency/NeutronRAG/neutronrag/results/response/dragonball/graphrag/2hop_30limit_2024-11-28_08-29-59.json",output_path = "dragonball.json"):
    with open(inpit_path, 'r') as file:
        data = json.load(file)
        context_str = ""
    for item in data:
        context = []
        context_str = ""
        retrieval_result = item["retrieve_results"]
        for key,value in retrieval_result.items():
            context.append(value)
            for seq in value:
                context_str = context_str+seq+"\n"

        item["context"] = context
        item["context_str"] = context_str
        item["question"] = item["query"]
        item["preamble"] = llama_preamble
        item["query"] = llama_query.format(question = item["question"])
        item["prompt"] =  item["preamble"] + item["context_str"] + item["query"]
        del item["retrieve_results"]
        del item["evidences"]
        del item["evidences_triplets"]
        del item["time_info"]
    with open(output_path, 'w') as outfile:
        json.dump(data, outfile, indent=4)

    print(f"Data has been updated and saved to {output_path}")

        


    
  
        





def load_llm(model_name):
    model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        # device_map=f"cuda:{device}",
        attn_implementation="sdpa",
    ).cuda()
    # attn_implementation="flash_attention_2")
    model.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False
    )

    return model, tokenizer


def llm_generate(prompt, model: LlamaForCausalLM, tokenizer: PreTrainedTokenizer):
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor(data=[input_ids], dtype=torch.int64).cuda()
    input_length = input_ids.size(-1)

    generation_config = GenerationConfig(
        do_sample=False,
        temperature=0,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=20,
        stop_strings=["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    )
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        tokenizer=tokenizer,
    )

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist())


import os

import third_party.sglang.python.sglang as sgl
from third_party.sglang.python.sglang.srt.server_args import ServerArgs

os.environ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"


def load_llm_sglang(model_name):
    server_args = ServerArgs(
        model_path=model_name,
        port=31000,
        host="127.0.0.1",
        device="cuda",
        base_gpu_id=2,
        context_length=10000,  # 输入长度会超过默认值，需要设置
        log_level="info",
        disable_overlap_schedule=True,
    )
    model = sgl.Engine(server_args=server_args)
    tokenizer = None
    return model, tokenizer


def llm_generate_sglang(prompt, model):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": 20,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }

    outputs = model.generate(prompt, sampling_params)
    print(outputs)
    print(type(outputs))
    return outputs.get("text", "").strip()


from third_party.sglang.python.sglang.srt.openai_api.protocol import DepCacheInfo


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





def graphrag(graphrag_data, model_name, log_file, backend, model=None, tokenizer=None):
    # if "llama" in model_name.lower():
    #     preamble = llama_preamble
    #     query = llama_query
    # elif "mistral" in model_name.lower():
    #     preamble = mistral_preamble
    #     query = mistral_query
    # elif "qwen" in model_name.lower():
    #     preamble = qwen_preamble
    #     query = qwen_query
    # else:
    #     raise NotImplementedError
    preamble = llama_preamble
    query = llama_query


    all_labels = []
    data = []
    all_time = []
    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        question = item["question"]
        context = item["context"][:10]
        answer = item["answer"]
        # TODO(sanzo): remove this if
        # if "context_str" not in item:
        #     context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
        # else:
        #     context_str = item["context_str"]

        context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
        knowledge_sequences_str = context_str

        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        generate_time = -time.time()
        if backend == "sglang":
            generate = llm_generate_sglang(prompt=prompt, model=model)
        elif backend == "sglang_depattn":
            generate = llm_generate_sglang_depattn(
                prompt=prompt,
                system=preamble,
                context=context,
                query=query_,
                model=model,
            )
        else:
            generate = llm_generate(prompt=prompt, model=model, tokenizer=tokenizer)
        generate_time += time.time()
        all_time.append(generate_time)

        # answer = [answer]
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        # print_text(f'{prompt}\n', color='yellow')
        # print_text(f'query_{i}: {query_}\n', color='blue')
        print_text(f"question_{i}: {question}\n", color="yellow")
        print_text(f"response_{i}: {generate}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        print_text(f"label_{i}: {label}\n", color="red")
        print_text(f"accuracy_{i}: {accuracy}\n", color="red")
        print_text(f"generate_time_{i}: {generate_time}\n", color="red")

        item["preamble"] = preamble
        item["query"] = query_
        item["answer"] = answer
        item["generated"] = generate
        item["label"] = label
        item["prompt"] = prompt
        item["accuracy"] = accuracy
        item["generate_time"] = generate_time
        data.append(item)
        save_to_json(file_path=log_file, data=data)

    # accuracy = get_accuracy(all_labels)
    # print_text(f"accuracy: {accuracy}\n")
    # average_time = np.average(all_time[3:])
    # print_text(f"average_time: {average_time}\n")
    return data


def summary_baseline(file_path = "/home/lipz/rag-cache/depattn/dragonball.json",device = "cuda:0",model = "/home/hdd/model/Meta-Llama-3-8B-Instruct"):
    torch.cuda.set_device(device)
    model_name = model.split("/")[-1]
    model, tokenizer = load_llm(model)
    data = read_json(file_path)
    log_file = f"{model_name}/dragonball_baseline_{get_date_now()}.json"
    data = graphrag(
         data, model_name, log_file, "sglang", model=model, tokenizer=tokenizer
     )




def summary_sglang_depattn(file_path = "/home/lipz/rag-cache/depattn/dragonball.json",device = "cuda:2",model= "/home/hdd/model/Llama3.1-8B-Instruct-hf-2024-12-20_09-14-23"):
    torch.cuda.set_device(device)
    model_name = model.split("/")[-1]
    model, tokenizer = load_llm_sglang(model)
    data = read_json(file_path)
    log_file = f"{model_name}/dragonball_depattn_{get_date_now()}.json"
    data = graphrag(
         data, model_name, log_file, "sglang_depattn", model=model, tokenizer=tokenizer
     )


def filter_one(file_path="dragonball_llama3.1_2_f1.json"):
    with open(file_path, 'r') as file:
        data = json.load(file)
    
    # 使用一个字典来去重
    unique_items = {}
    
    for item in data:
        item_id = item.get("id")  # 假设每个 item 都有一个 id 字段
        if item_id not in unique_items:
            unique_items[item_id] = item  # 如果没有这个 id，加入字典
    
    # 获取去重后的列表
    filtered_data = list(unique_items.values())
    
    # 将去重后的数据保存回原文件
    with open(file_path, 'w') as file:
        json.dump(filtered_data, file, ensure_ascii=False, indent=4)
    
    # 返回去重后的数据
    return filtered_data


def f1_mean(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    score = 0
    num = len(data)
    for item in  data:
        score = score + item["score"]
    return score/num





if __name__ == "__main__":

    # parser = argparse.ArgumentParser()

    # logging.basicConfig(
    #     level=logging.INFO,
    #     format="%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s",
    # )

    # parser.add_argument(
    #     "--model", type=str, default="/home/hdd/model/Meta-Llama-3-8B-Instruct"
    # )
    # parser.add_argument("--device", type=int, default=0)
    # parser.add_argument("--dataset", type=str, default="rgb")
    # # parser.add_argument("--db", type=str, default=None)
    # parser.add_argument("--ent", type=int, default=10, help="number of entities")
    # parser.add_argument(
    #     "--limit",
    #     type=int,
    #     default=30,
    #     help="number of triples retrieved for each entity",
    # )
    # parser.add_argument(
    #     "--pruning",
    #     type=int,
    #     default=-1,
    #     help="number of triples retrieved for each entity",
    # )
    # parser.add_argument(
    #     "--backend",
    #     type=str,
    #     default=None,
    #     help="Select the inference backend.",
    # )
    # args = parser.parse_args()

    # print(args)
    # torch.cuda.set_device(args.device)
    # if args.backend == "sglang" or args.backend == "sglang_depattn":
    #     model, tokenizer = load_llm_sglang(args.model)
    # else:
    #     model, tokenizer = load_llm(args.model)
    # model_name = args.model.split("/")[-1]



    # create_dir(f"./cache/{model_name}")
    # if args.pruning > 0:
    #     data_file = f"./cache/{args.dataset}_ent{args.ent}_pruning{args.pruning}.json"
    #     log_file = f"./cache/{model_name}/{args.dataset}_ent{args.ent}_pruning{args.pruning}_baseline_{get_date_now()}.json"
    # else:
    #     data_file = f"./cache/{args.dataset}_ent{args.ent}_limit{args.limit}.json"
    #     log_file = f"./cache/{model_name}/{args.dataset}_ent{args.ent}_limit{args.limit}_baseline.json"
    # assert file_exist(data_file), data_file
    # data = read_json(file_path=data_file)
    # print(f"load from {data_file}")

    # data = graphrag(
    #     data, model_name, log_file, args.backend, model=model, tokenizer=tokenizer
    # )



    ####test generate summary dragonball#########
    # data = read_json(file_path="dragonball.json")
    # log_file = f"dragonball_baseline_{get_date_now()}.json"



    # data = graphrag(
    #     data, model_name, log_file, args.backend, model=model, tokenizer=tokenizer
    # )


# Llama3.1-8B-Instruct-hf-2024-12-20_09-14-23
# ./cache/Llama3.1-8B-Instruct-hf/dragonball_baseline_2025-02-26_10-47-42.json

# sglang后端运行指令
# python baseline.py --model /home/hdd/model/Meta-Llama-3-8B-Instruct --dataset rgb  --ent 10 --pruning 30 --device 2 --backend sglang
# sglang_depattn后端运行指令
# python baseline.py --model /home/lipz/rag-cache/depattn/model/Meta-Llama-3-8B-Instruct-2025-02-02_18-19-46/checkpoint-67 --dataset dragonball  --ent 10 --pruning 30 --device 2 --backend sglang_depattn

    # transfer_summary()

    # asyncio.run(ragas_test())
    ragas_evaluate()
    # summary_baseline()
    # summary_sglang_depattn()
    # filter_one()
    # print("baseline:",f1_mean("/home/lipz/rag-cache/depattn/dragonball_llama3.1_baselinegpt_f1.json"))
    # print("fine tuning:",f1_mean("/home/lipz/rag-cache/depattn/dragonball_llama3.1_tuning_f1.json"))
