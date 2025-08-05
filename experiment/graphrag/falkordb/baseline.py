# from utils.base import print_text
import argparse
import sys
import time

import numpy as np
from tqdm import tqdm

from utils import (
    checkanswer,
    checkanswer_rougel,
    create_dir,
    file_exist,
    get_accuracy,
    get_accuracy_rougel,
    get_date_now,
    read_json,
    save_to_json,
)
from utils.base import print_text
from utils.llm_env import LLMEnv
from utils.prompt import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)

sys.path.append(".")


def graphrag(
    graphrag_data,
    model_name,
    log_file,
    backend,
    llm: LLMEnv,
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
        context = item["context"][:8]
        answer = item["answer"]

        context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
        knowledge_sequences_str = context_str

        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        generate_time = -time.time()
        if backend == "sglang":
            generate, prompt_tokens, cache_tokens, cache_rate = llm.complete(
                prompt=prompt, return_info=True
            )
            all_prompt_tokens.append(prompt_tokens)
            all_cache_tokens.append(cache_tokens)
            all_cache_rate.append(cache_rate)
        elif backend == "sglang_depattn":
            generate, prompt_tokens, cache_tokens, cache_rate = llm.complete_depattn(
                prompt=prompt,
                system=preamble,
                context=context,
                query=query_,
                return_info=True,
            )

            all_prompt_tokens.append(prompt_tokens)
            all_cache_tokens.append(cache_tokens)
            all_cache_rate.append(cache_rate)
        elif backend == "vllm" or backend == "huggingface":
            generate, input_length, generate_len, time_generate = llm.complete(
                prompt=prompt, return_info=True
            )
        else:
            raise NotImplementedError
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
        if "sglang" in backend:
            print_text(f"prompt_tokens_{i}: {prompt_tokens}\n", color=None)
            print_text(f"cache_tokens_{i}: {cache_tokens}\n", color=None)
            print_text(f"cache_rate_{i}: {cache_rate}\n", color="yellow")
            print_text(
                f"avg_prompt_tokens: {np.average(all_prompt_tokens)}\n", color=None
            )
            print_text(
                f"avg_cache_tokens: {np.average(all_cache_tokens)}\n", color=None
            )
            print_text(
                f"avg_cache_rate: {np.average(all_cache_rate)}\n", color="yellow"
            )

        item["preamble"] = preamble
        item["query"] = query_
        item["answer"] = answer
        item["generated"] = generate
        item["label"] = label
        item["prompt"] = prompt
        item["accuracy"] = accuracy
        item["generate_time"] = generate_time
        item["avg_generate_time"] = np.average(all_time)

        if "sglang" in backend:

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
            "max_tokens": llm.max_tokens,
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
    if args.backend == "sglang" or args.backend == "sglang_depattn":
        llm = LLMEnv(
            backend="sglang",
            model=args.model,
            max_tokens=args.max_tokens,
            temperature=0,
            tp_size=len(args.device),
            memory_utilization=0.85,
            gpu_id=args.device[0],
        )

    elif args.backend == "vllm":
        llm = LLMEnv(
            backend="vllm",
            model=args.model,
            max_tokens=args.max_tokens,
            tp_size=len(args.device),
            memory_utilization=0.85,
            enable_prefix_caching=False,
            temperature=0,
        )
    elif args.backend == "huggingface":
        llm = LLMEnv(
            backend="huggingface",
            model=args.model,
            max_tokens=args.max_tokens,
            device=args.device[0],
        )
    else:
        raise NotImplementedError

    if "checkpoint" in args.model:
        model_name = args.model.split("/")[-2]
    else:
        model_name = args.model.split("/")[-1]

    create_dir(f"./acc/{model_name}")

    data_file = args.input_file
    if "dragonball" in data_file.lower():
        checkanswer = checkanswer_rougel
        get_accuracy = get_accuracy_rougel

    file_name = data_file.split("/")[-1]
    log_file = (
        f"./acc/{model_name}/{file_name[:-5]}_{args.backend}_{get_date_now()}.json"
    )

    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)

    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)
    graphrag(
        data[:num],
        model_name,
        log_file,
        args.backend,
        llm,
    )
