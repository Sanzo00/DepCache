# from llama_index.core.utils import print_text
# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
import time

import torch

# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from sklearn.model_selection import train_test_split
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
import third_party.sglang.python.sglang as sgl
from data.multihop_info import get_multihop_infer_questions_answer
from data.rgb_info import get_rgb_questions_answer
from database.entitiesdb import EntitiesDB
from database.nebulagraph import NebulaDB
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
from utils import (
    checkanswer,
    create_dir,
    file_exist,
    get_accuracy,
    read_json,
    save_to_json,
)


def load_llm(model_name, tp=1):
    if tp == 1:
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=model_name,
            torch_dtype=torch.bfloat16,
            # device_map=f"cuda:{device}",
            attn_implementation="sdpa",
        ).cuda()
    else:
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=model_name,
            torch_dtype=torch.bfloat16,
            # device_map=f"cuda:{device}",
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
        temperature=1.0,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_tokens,
        #  tokenizer=tokenizer,
        #  stop_strings=[
        #      '<|im_end|>', "<|eot_id|>",
        #      "<|end_of_text|>", "<|endoftext|>"
        #  ]
    )
    generate_time = -time.time()
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        # tokenizer=tokenizer
    )
    generate_time += time.time()

    output_ids = outputs[0][input_length:]

    return input_ids, output_ids, generate_time


import os

os.environ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"


def load_llm_sglang(model_name, gpu_id=2, tp=1):
    server_args = ServerArgs(
        model_path=model_name,
        port=31000,
        host="127.0.0.1",
        device="cuda",
        tp_size=tp,
        base_gpu_id=gpu_id,
        chunked_prefill_size=20000,
        mem_fraction_static=0.98,
        context_length=20000,  # 输入长度会超过默认值，需要设置
        log_level="info",
        disable_overlap_schedule=True,
    )
    model = sgl.Engine(server_args=server_args)
    tokenizer = None
    return model, tokenizer


def llm_generate_sglang(prompt, model, max_tokens=20):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": max_tokens,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }

    generate_time = -time.time()
    outputs = model.generate(prompt, sampling_params)
    generate_time += time.time()
    return generate_time, outputs.get("text", "").strip()


from tqdm import tqdm

llama_preamble = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nWrite a high-quality answer for the given question using only the following relevant search results.\n\n"

llama_query = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided search knowledge sequences (some of which might be irrelevant). If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|eot_id|><|start_header_id|>assistant<|end_header_id|>"

llama_query_norag = "<|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|eot_id|><|start_header_id|>assistant<|end_header_id|>"


qwen_preamble = "<|im_start|>system\nWrite a high-quality answer for the given question using only the following relevant search results."

qwen_query = "<|im_end|>\n<|im_start|>user\nPlease write a high-quantify answer for the given question using only the provided search knowledge sequences (some of which might be irrelevant). If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|im_end|>\n<|im_start|>assistant\n"

qwen_query_norag = "<|im_start|>user\nPlease write a high-quantify answer for the given question. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|im_end|>\n<|im_start|>assistant\n"


def generate_cost(prompts, log_file, model, tokenizer, backend, max_tokens=20):
    data = []
    for prompt in prompts:
        if backend == "sglang":
            generate_time, generate_text = llm_generate_sglang(
                prompt=prompt, model=model, max_tokens=max_tokens
            )
            input_ids_l = 0
            output_ids_l = 0
        else:
            input_ids, output_ids, generate_time = llm_generate(
                prompt=prompt, model=model, tokenizer=tokenizer, max_tokens=max_tokens
            )
            generate_text = tokenizer.decode(token_ids=output_ids.tolist())
            input_ids_l = input_ids.size(-1)
            output_ids_l = output_ids.size(-1)
        data.append(
            {
                "prompt": prompt,
                "generate": generate_text,
                "input_length": input_ids_l,
                "output_length": output_ids_l,
                "generate_time": generate_time,
            }
        )
        print("len(input_ids)", input_ids_l)
        print("len(output_ids)", output_ids_l)
        print("generate_time", generate_time)

    all_generate_time = [item["generate_time"] for item in data]
    all_input_length = [item["input_length"] for item in data]

    import numpy as np

    avg_time = np.average(all_generate_time[3:])
    avg_input_length = np.average(all_input_length)

    print("average generate time:", avg_time)
    print("average input length:", avg_input_length)
    data.append(
        {
            "avg_generate_time": avg_time,
            "avg_input_length": avg_input_length,
        }
    )

    save_to_json(log_file, data)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s",
    )

    parser.add_argument("--model", type=str, default="/home/hdd/model/Meta-Llama-3-8B")
    parser.add_argument(
        "--device", type=int, nargs="+", default=[0], help="List of device IDs"
    )
    parser.add_argument("--input_file", type=str)
    parser.add_argument("--num", type=int, default=-1)
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Select the inference backend.",
    )
    args = parser.parse_args()

    print(args)

    model_name = args.model.split("/")[-1]
    dataset = args.input_file.split("/")[-1]

    if args.backend == "sglang":
        model, tokenizer = load_llm_sglang(
            args.model, gpu_id=args.device[0], tp=len(args.device)
        )
    else:
        if len(args.device) == 1:
            torch.cuda.set_device(args.device[0])
        model, tokenizer = load_llm(args.model, tp=len(args.device))

    data_file = args.input_file
    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)
    data = data[: args.num]
    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)
    data = data[:num]

    create_dir("./log/1")
    from utils.base import get_date_now

    # graphrag
    log_file = (
        f"./log/1/graphrag_{args.backend}_{dataset}_{model_name}_{get_date_now()}.json"
    )
    graphrag_prompts = []
    for i, item in enumerate(tqdm(data, total=len(data))):
        prompt = item["prompt"]
        graphrag_prompts.append(prompt)

    generate_cost(
        prompts=graphrag_prompts,
        log_file=log_file,
        model=model,
        tokenizer=tokenizer,
        backend=args.backend,
        max_tokens=args.max_tokens,
    )

    # no_graphrag
    log_file = f"./log/1/no_graphrag_{args.backend}_{dataset}_{model_name}_{get_date_now()}.json"
    no_graphrag_prompts = []

    if "llama" in model_name.lower():
        query = llama_query_norag
    elif "qwen" in model_name.lower():
        query = qwen_query_norag
    else:
        raise NotImplementedError

    for i, item in enumerate(tqdm(data, total=len(data))):
        question = item["question"]
        query_ = query.format(question=question)
        no_graphrag_prompts.append(query_)

    generate_cost(
        prompts=no_graphrag_prompts,
        log_file=log_file,
        model=model,
        tokenizer=tokenizer,
        backend=args.backend,
        max_tokens=args.max_tokens,
    )
