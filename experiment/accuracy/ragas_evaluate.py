# from llama_index.core.utils import print_text
import argparse
import asyncio
import json
import os

# from sklearn.model_selection import train_test_split
import sys

from langchain_openai import ChatOpenAI, OpenAI

# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from ragas import SingleTurnSample, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import *
from ragas.metrics import AspectCritic
from ragas.metrics._factual_correctness import FactualCorrectness
from tqdm import tqdm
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

from depattn.prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)
from utils import (
    checkanswer,
    create_dir,
    file_exist,
    get_accuracy,
    get_date_now,
    read_json,
    save_to_json,
)


class Ragas_evaluator:
    def __init__(self, llm, mode):
        self.evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model=llm))
        self.mode = mode

    def evaluate(self, file_path, output_path):
        scorer = FactualCorrectness(mode=self.mode, atomicity="high", coverage="high")
        evaluator_llm = self.evaluator_llm

        data = read_json(file_path)

        output_data = []

        save_to_json(output_path, output_data)

        for idx, item in enumerate(tqdm(data, desc="Evaluating", unit="item")):

            for attempt in range(3):
                try:
                    if "llama" in file_path:
                        sample_item = SingleTurnSample()
                        sample_item.response = item["generate"].rstrip("\n<|eot_id|>")
                        sample_item.reference = item["answer"]

                        scorer.llm = evaluator_llm
                        score = asyncio.run(scorer.single_turn_ascore(sample_item))

                        item["score"] = score

                        output_data.append(item)
                        save_to_json(output_path, output_data)

                        break  # 成功时跳出循环
                    elif "mistral" in file_path:
                        sample_item = SingleTurnSample()
                        sample_item.response = item["generated"]
                        sample_item.reference = item["answer"]

                        scorer.llm = evaluator_llm
                        score = asyncio.run(scorer.single_turn_ascore(sample_item))

                        item["score"] = score

                        output_data.append(item)
                        save_to_json(output_path, output_data)

                except Exception as e:
                    print(
                        f"Attempt {attempt + 1} failed for item: {item['id']}, Error: {e}"
                    )

    @staticmethod
    def f1_mean(file_path):
        with open(file_path, "r") as file:
            data = json.load(file)
        score = 0
        num = len(data)
        for item in data:
            score = score + item["score"]
        return score / num

    @staticmethod
    def remain_only(file_path):

        with open(file_path, "r") as file:
            data = json.load(file)

        seen_ids = set()
        filtered_data = []

        for item in data:
            item_id = item.get("id")
            if item_id not in seen_ids:
                seen_ids.add(item_id)
                filtered_data.append(item)

        with open(file_path, "w") as file:
            json.dump(filtered_data, file, indent=4)


def set_llm_env(model_name):
    if "gpt" in model_name.lower():
        config_path = "/home/yuanh/rag-cache/depattn/openai_config.json"
    elif "deepseek" in model_name.lower():
        config_path = "/home/yuanh/rag-cache/depattn/deepseek_config.json"
    else:
        config_path = "/home/yuanh/rag-cache/depattn/ollama_config.json"

    assert file_exist(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    print_text(f"llm config: {config}\n", color="yellow")

    os.environ["OPENAI_API_KEY"] = config["api_key"]
    os.environ["OPENAI_API_BASE"] = config["base_url"]
    os.environ["LLM_MODEL"] = config["model"]


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--llm", type=str, default="ollama", choices=["chatgpt", "ollama", "deepseek"]
    )
    # parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--mode", type=str, default="f1", choices=["precision", "recall", "f1"]
    )

    args = parser.parse_args()

    set_llm_env(args.llm)

    # rag-cache/depattn/cache/ragas/dragonball_baseline_2025-02-28_09-57-11.json
    # rag-cache/depattn/cache/ragas/dragonball_dep.json

    evaluator = Ragas_evaluator(llm=args.llm, mode=args.mode)
    # dragonball_basline = (
    #     "rag-cache/depattn/cache/ragas/dragonball_baseline_2025-02-28_09-57-11.json"
    # )
    # dragonball_dep = "./dragonball_dep.json"
    # evaluator.evaluate(file_path=dragonball_dep, output_path="./output.json")

    # python ragas_evaluate.py --llm ollama  --mode f1
