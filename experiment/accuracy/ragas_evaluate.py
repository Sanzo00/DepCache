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



class Ragas_evaluator():
    def __init__(self, llm,mode):
        self.evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model=llm))
        self.mode = mode


    def evaluate(self,file_path,out_path):
        scorer = FactualCorrectness(mode=self.mode, atomicity="high", coverage="high")
        evaluator_llm = self.evaluator_llm

        with open(file_path, 'r') as file:
            data = json.load(file)
        
        output_file_path = out_path
        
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
                    outfile.write("\t")  # 写入 tab 缩进
                    json.dump(item, outfile, ensure_ascii=False, indent=4)  # 写入 JSON 元素
                    
                    # 如果不是最后一个条目，写入逗号
                    if idx < len(data) - 1:
                        outfile.write(",\n")  
                    else:
                        outfile.write("\n") 

                except Exception as e:
                    print(f"Error processing item: {item['id']}, Error: {e}")
                    continue

            outfile.write("]")  

    @staticmethod
    def transfer_summary(input_path="/home/chency/NeutronRAG/neutronrag/results/response/dragonball/graphrag/2hop_30limit_2024-11-28_08-29-59.json", output_path="dragonball.json"):
        """
        处理输入文件的数据，将其格式化并保存到输出文件。

        :param input_path: 输入文件路径，默认为某个具体路径
        :param output_path: 输出文件路径，默认为 "dragonball.json"
        """
        # 读取数据
        with open(input_path, 'r') as file:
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
            item["preamble"] = llama_preamble  # 使用类变量
            item["query"] = llama_query.format(question=item["question"])  # 使用类变量
            item["prompt"] = item["preamble"] + item["context_str"] + item["query"]
            
            # 删除不需要的字段
            del item["retrieve_results"]
            del item["evidences"]
            del item["evidences_triplets"]
            del item["time_info"]
        
        # 写入更新后的数据
        with open(output_path, 'w') as outfile:
            json.dump(data, outfile, indent=4)

        print(f"Data has been updated and saved to {output_path}")
    
    @staticmethod
    def f1_mean(file_path):
        with open(file_path, 'r') as file:
            data = json.load(file)
        score = 0
        num = len(data)
        for item in  data:
            score = score + item["score"]
        return score/num







if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s",
    )

    parser.add_argument(
        "--llm", type=str, default="/home/hdd/model/Meta-Llama-3-8B-Instruct"
    )
    # parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--mode", type=str, default="f1",choices=["precision", "recall", "f1"])

    args = parser.parse_args()
    if "gpt" in args.llm.lower():
        os.environ["OPENAI_API_KEY"] = "sk-6jOxYQjNjn9E1FMb9KlGo18gAWrWqfetKnUzQ4O6F5d7t23P"
        os.environ["OPENAI_API_BASE"] = "https://api.aigc798.com/v1/"
    elif "deepseek" in args.llm.lower():
        os.environ["OPENAI_API_KEY"] = "sk-c5d7e9a460ef4747ba90fd586391efd3"
        os.environ["OPENAI_API_BASE"] = "https://api.deepseek.com/v1"
    else:
        os.environ["OPENAI_API_KEY"] = "ollama"
        os.environ["OPENAI_API_BASE"] = "http://localhost:11434/v1"
    # rag-cache/depattn/cache/ragas/dragonball_baseline_2025-02-28_09-57-11.json
    # rag-cache/depattn/cache/ragas/dragonball_dep.json
    evaluator = Ragas_evaluator(llm=args.llm,mode=args.mode)
    dragonball_basline = "rag-cache/depattn/cache/ragas/dragonball_baseline_2025-02-28_09-57-11.json"
    dragonball_dep = "rag-cache/depattn/cache/ragas/dragonball_dep.json"
    evaluator.evaluate(file_path=dragonball_dep,out_path="rag-cache/depattn/cache/ragas/.....")


    # 指令   python ragas_evaluate.py --llm gpt-4o  --mode f1