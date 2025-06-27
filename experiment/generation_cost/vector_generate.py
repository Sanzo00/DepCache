# from llama_index.core.utils import print_text
import argparse
import sys
import time

import numpy as np
import torch

# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text

# from prompt_template import (
#     llama_preamble_vector,
#     llama_query_vector,
#     mistral_preamble_vector,
#     mistral_query_vector,
#     qwen_preamble_vector,
#     qwen_query_vector,
# )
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

from utils import (
    checkanswer,
    create_dir,
    file_exist,
    get_accuracy,
    get_date_now,
    read_json,
    save_to_json,
)

sys.path.append(".")

llama_preamble_vector = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference text chunks retrieved by vector similarity that may help you in answering the user's question.\n\n"
llama_query_vector = "<|eot_id|>\n<|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}<|eot_id|>\n<|start_header_id|>assistant<|end_header_id|>"

mistral_preamble_vector = "<s>[INST] You are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference text chunks retrieved by vector similarity that may help you in answering the user's question.\n\n"
mistral_query_vector = "\n\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}\nAnswer: [/INST]"

qwen_preamble_vector = "<|im_start|>system\nYou are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference text chunks retrieved by vector similarity that may help you in answering the user's question.\n\n"
qwen_query_vector = "<|im_end|>\n<|im_start|>user\nPlease write a high-quantify answer for the given question using only the provided context information (some of which might be irrelevant). Answer directly without explanation and keep the response short and direct.\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n"


def load_llm(model_name, device):
    # torch.cuda.set_device(device[0])
    if len(device) == 1:
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=model_name,
            torch_dtype=torch.bfloat16,
            # device_map=f"cuda:{device}",
            attn_implementation="sdpa",
        ).cuda()
        # attn_implementation="flash_attention_2")
    else:
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )

    model.eval()
    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False
    )

    return model, tokenizer


def llm_generate(
    prompt, model: LlamaForCausalLM, tokenizer: PreTrainedTokenizer, max_tokens=20
):
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor(data=[input_ids], dtype=torch.int64).cuda()
    input_length = input_ids.size(-1)

    generation_config = GenerationConfig(
        do_sample=False,
        temperature=0,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_tokens,
        stop_strings=["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    )
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        tokenizer=tokenizer,
    )

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist()), input_length


def vector_generate(
    vectorrag_data,
    model_name,
    log_file,
    model=None,
    tokenizer=None,
    max_tokens=20,
    top=5,
):
    if "llama" in model_name.lower():
        preamble = llama_preamble_vector
        query = llama_query_vector
    elif "mistral" in model_name.lower():
        preamble = mistral_preamble_vector
        query = mistral_query_vector
    elif "qwen" in model_name.lower():
        preamble = qwen_preamble_vector
        query = qwen_query_vector
    else:
        raise NotImplementedError("没有此模型的提示词!")

    all_labels = []
    data = []
    all_time = []
    all_length = []

    for i, item in enumerate(tqdm(vectorrag_data, total=len(vectorrag_data))):
        question = item["question"]
        context = item["context"]
        answer = item["answer"]

        context_str = "".join(context[:top])
        query_ = query.format(question=question)

        prompt = preamble + context_str + query_

        generate_time = -time.time()
        generate, input_length = llm_generate(
            prompt=prompt, model=model, tokenizer=tokenizer, max_tokens=max_tokens
        )
        generate_time += time.time()
        all_time.append(generate_time)
        all_length.append(input_length)

        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        print_text(f"question_{i}: {question}\n", color="blue")
        print_text(f"response_{i}: {generate}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        print_text(f"accuracy_{i}: {accuracy}\n", color="green")
        print_text(f"input_length_{i}: {input_length}\n", color="yellow")
        print_text(f"generate_time_{i}: {generate_time}\n", color="yellow")
        print_text(f"avg_generate_time_{i}: {np.average(all_time)}\n", color="yellow")

        item_new = {
            "id": item["id"],
            "question": query_,
            "answer": item["answer"],
            "response": generate,
            "accuracy": accuracy,
            "input_length": input_length,
            "generate_time": generate_time,
            "avg_generate_time": np.average(all_time),
        }

        data.append(item_new)
        save_to_json(file_path=log_file, data=data)

    data.append(
        {
            "max_tokens": max_tokens,
            "avg_accuracy": get_accuracy(all_labels),
            "avg_input_length": np.average(all_length),
            "average_time": np.average(all_time[3:]),
        }
    )
    print_text(f"{data[-1]}\n", color="yellow")
    save_to_json(file_path=log_file, data=data)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", type=str, default="/home/hdd/model/Meta-Llama-3-8B-Instruct"
    )
    parser.add_argument(
        "--device", type=int, nargs="+", default=[0], help="List of device IDs"
    )
    parser.add_argument(
        "--input_file",
        type=str,
    )
    parser.add_argument(
        "--num",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--log_file",
        type=str,
    )
    args = parser.parse_args()

    print(args)

    model, tokenizer = load_llm(args.model, args.device)

    model_name = args.model.split("/")[-1]

    create_dir(f"./log/{args.log_file}/{model_name}")

    data_file = args.input_file

    dataset = data_file.split("/")[-1].split("_")[0]
    log_file = f"./log/{args.log_file}/{model_name}/{dataset}_vector_top{args.top}_num{args.num}_{get_date_now()}.json"

    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)

    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)
    vector_generate(
        data[:num],
        model_name,
        log_file,
        model=model,
        tokenizer=tokenizer,
        max_tokens=args.max_tokens,
        top=args.top,
    )
