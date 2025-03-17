# from llama_index.core.utils import print_text
import argparse
import sys
import time

import numpy as np
import torch
from llama_index.core.utils import print_text
from tqdm import tqdm
from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)

import third_party.sglang.python.sglang as sgl
from depattn.prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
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
# import os
# os.environ["SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN"] = "1"


def load_llm_sglang(model_name, gpu_id=2, tp=1):
    server_args = ServerArgs(
        model_path=model_name,
        port=31000,
        host="127.0.0.1",
        device="cuda",
        tp_size=tp,
        base_gpu_id=gpu_id,
        chunked_prefill_size=20000,
        mem_fraction_static=0.9,
        # context_length=20000,  # 输入长度会超过默认值，需要设置
        log_level="info",
        disable_overlap_schedule=True,
    )
    model = sgl.Engine(server_args=server_args)
    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False
    )
    return model, tokenizer


def llm_generate_sglang(prompt, model, max_tokens=20):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": max_tokens,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }
    model.tokenizer_manager.flush_cache()
    outputs = model.generate(prompt, sampling_params)
    prompt_tokens = outputs["meta_info"]["prompt_tokens"]
    cached_tokens = outputs["meta_info"]["cached_tokens"]
    cache_hit_rate = cached_tokens / prompt_tokens
    return outputs.get("text", "").strip(), prompt_tokens, cached_tokens, cache_hit_rate


from third_party.sglang.python.sglang.srt.openai_api.protocol import DepCacheInfo


def llm_generate_sglang_depattn(prompt, system, context, query, model, max_tokens=20):
    sampling_params = {
        "temperature": 0,
        "max_new_tokens": max_tokens,
        "stop": ["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    }
    depcache_info = DepCacheInfo(system=system, context=context, query=query)
    model.tokenizer_manager.flush_cache()
    outputs = model.generate(
        prompt=prompt, sampling_params=sampling_params, depcache_info=depcache_info
    )
    prompt_tokens = outputs["meta_info"]["prompt_tokens"]
    cached_tokens = outputs["meta_info"]["cached_tokens"]
    cache_hit_rate = cached_tokens / prompt_tokens
    return outputs.get("text", "").strip(), prompt_tokens, cached_tokens, cache_hit_rate


def truncate_context(tokenizer, preamble, context, query_, token_num=-1):
    preamble_token_num = len(tokenizer.encode(preamble, add_special_tokens=False))
    query_token_num = len(tokenizer.encode(query_, add_special_tokens=False))
    context_token_num = token_num - preamble_token_num - query_token_num

    if context_token_num <= 0:
        raise ValueError("token_num is too small!")

    truncated_context = []
    accumulated_token_num = 0

    for subgraph in context:
        # 忽略path等于1的subgraph
        if len(subgraph) == 1:
            continue

        subgraph_tokens = [
            tokenizer.encode(path, add_special_tokens=False) for path in subgraph
        ]
        subgraph_token_num = sum(len(tokens) for tokens in subgraph_tokens)
        # print_text(f"subgraph_token_num: {subgraph_token_num}\n", color="red")

        if accumulated_token_num + subgraph_token_num <= context_token_num:
            truncated_context.append(subgraph)
            accumulated_token_num += subgraph_token_num
        else:
            remaining_token_num = context_token_num - accumulated_token_num
            truncated_subgraph = []

            for tokens, text in zip(subgraph_tokens, subgraph):
                if len(tokens) <= remaining_token_num:
                    truncated_subgraph.append(text)
                    remaining_token_num -= len(tokens)
                else:
                    truncated_text = tokenizer.decode(tokens[:remaining_token_num])
                    truncated_subgraph.append(truncated_text)
                    break

            # print_text(f"truncated_subgraph: {truncated_subgraph}\n", color="red")
            truncated_context.append(truncated_subgraph)
            break
    # print_text(f"truncated_context: {truncated_context}\n", color="blue")
    return truncated_context


def graphrag(
    graphrag_data,
    model_name,
    log_file,
    backend,
    model=None,
    max_tokens=20,
    token_num=-1,
):
    if "llama" in model_name.lower():
        preamble = llama_preamble
        query = llama_query
    elif "mistral" in model_name.lower():
        preamble = mistral_preamble
        query = mistral_query
    elif "qwen" in model_name.lower():
        preamble = qwen_preamble
        query = qwen_query
    else:
        raise NotImplementedError

    all_labels = []
    data = []
    all_time = []
    all_prompt_tokens = []
    all_cache_tokens = []
    all_cache_rate = []
    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        question = item["question"]
        context = item["context"]
        answer = item["answer"]

        if token_num != -1:
            truncated_context = truncate_context(
                tokenizer, preamble, context, query, token_num
            )
        else:
            truncated_context = []
            for subgraph in context:
                # 忽略path等于1的subgraph
                if len(subgraph) == 1:
                    continue
                truncated_context.append(subgraph)

        context_str = "".join(["".join(kg_seqs) for kg_seqs in truncated_context])
        knowledge_sequences_str = context_str
        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        generate_time = -time.time()
        if backend == "sglang":
            generate, prompt_tokens, cache_tokens, cache_rate = llm_generate_sglang(
                prompt=prompt, model=model, max_tokens=max_tokens
            )
            all_prompt_tokens.append(prompt_tokens)
            all_cache_tokens.append(cache_tokens)
            all_cache_rate.append(cache_rate)
        elif backend == "sglang_depattn":
            generate, prompt_tokens, cache_tokens, cache_rate = (
                llm_generate_sglang_depattn(
                    prompt=prompt,
                    system=preamble,
                    context=truncated_context,  # 传入裁剪后的context
                    query=query_,
                    model=model,
                    max_tokens=max_tokens,
                )
            )
            all_prompt_tokens.append(prompt_tokens)
            all_cache_tokens.append(cache_tokens)
            all_cache_rate.append(cache_rate)
        else:
            raise ValueError("Please input the correct backend!")
        generate_time += time.time()
        all_time.append(generate_time)

        # answer = [answer]
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        # print_text(f'{prompt}\n', color='yellow')
        # print_text(f'query_{i}: {query_}\n', color='blue')
        print_text(f"question_{i}: {question}\n", color="blue")
        print_text(f"response_{i}: {generate}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        # print_text(f"label_{i}: {label}\n", color="red")
        print_text(f"accuracy_{i}: {accuracy}\n", color="green")
        print_text(f"generate_time_{i}: {generate_time}\n", color="yellow")
        print_text(f"avg_generate_time_{i}: {np.average(all_time)}\n", color="yellow")
        print_text(f"prompt_tokens_{i}: {prompt_tokens}\n", color=None)
        print_text(f"cache_tokens_{i}: {cache_tokens}\n", color=None)
        print_text(f"cache_rate_{i}: {cache_rate}\n", color="yellow")
        print_text(f"avg_prompt_tokens: {np.average(all_prompt_tokens)}\n", color=None)
        print_text(f"avg_cache_tokens: {np.average(all_cache_tokens)}\n", color=None)
        print_text(f"avg_cache_rate: {np.average(all_cache_rate)}\n", color="yellow")
        item["truncated_context"] = truncated_context
        item["preamble"] = preamble
        item["query"] = query_
        item["answer"] = answer
        item["generated"] = generate
        item["label"] = label
        item["prompt"] = prompt
        item["accuracy"] = accuracy
        item["generate_time"] = generate_time
        item["avg_generate_time"] = np.average(all_time)
        item["prompt_tokens"] = prompt_tokens
        item["cache_tokens"] = cache_tokens
        item["cache_rate"] = cache_rate
        item["avg_prompt_tokens"] = np.average(all_prompt_tokens)
        item["avg_cache_tokens"] = np.average(all_cache_tokens)
        item["avg_cache_rate"] = np.average(all_cache_rate)

        data.append(item)
        save_to_json(file_path=log_file, data=data)

    data.append(
        {
            "accuracy": get_accuracy(all_labels),
            "average_time": np.average(all_time[3:]),
            "sample_num": len(graphrag_data),
            "max_tokens": max_tokens,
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
        "--log_dir",
        type=str,
        default="",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=-1,
    )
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
    parser.add_argument(
        "--token_num",
        type=int,
        default=-1,
        help="Select the prompt length.",
    )

    args = parser.parse_args()

    print(args)
    model, tokenizer = load_llm_sglang(
        args.model, gpu_id=args.device[0], tp=len(args.device)
    )

    if "checkpoint" in args.model:
        model_name = args.model.split("/")[-2]
    else:
        model_name = args.model.split("/")[-1]

    create_dir(f"./log/{args.log_dir}")
    data_file = args.input_file

    file_name = data_file.split("/")[-1]
    log_file = f"./log/{args.log_dir}/{model_name}_{file_name[:-5]}_{args.backend}_{get_date_now()}_token_{args.token_num}.json"
    print("log_file:", log_file)
    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)

    data = data[: args.num]
    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)
    graphrag(
        data[:num],
        model_name,
        log_file,
        args.backend,
        model=model,
        max_tokens=args.max_tokens,
        token_num=args.token_num,
    )
