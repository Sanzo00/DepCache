import warnings

warnings.filterwarnings("ignore")
import argparse
import time

import numpy as np
import torch
from attention_sinks import AutoModelForCausalLM
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig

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
from utils.prompt import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)


@torch.no_grad()
def greedy_generate(model, tokenizer, prompts, max_new_gen: int = 1000):

    past_key_values = None
    input_lengths = []
    all_time = []
    for prompt_index, prompt in enumerate(prompts):
        # Use the chat template initially, as it adds the system prompt if the model has one, and then use [INST] and [/INST]
        if prompt_index == 0:
            max_new_tokens = 1
        else:
            max_new_tokens = max_new_gen

        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        input_ids = input_ids.to(model.device)
        input_lengths.append(input_ids.shape[1])

        generated_ids = []
        generate_time = -time.time()
        model_time = 0
        logit_time = 0
        pastkv_time = 0
        append_time = 0

        other_time = 0
        print(f"{max_new_tokens=}")
        for _ in range(max_new_tokens):

            model_time -= time.time()
            outputs = model(input_ids, past_key_values=past_key_values, use_cache=True)
            model_time += time.time()

            pastkv_time -= time.time()
            past_key_values = outputs.past_key_values
            pastkv_time += time.time()

            logit_time -= time.time()
            pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
            logit_time += time.time()

            append_time -= time.time()
            if prompt_index == len(prompts) - 1:
                generated_ids.append(pred_token_idx.item())

                other_time -= time.time()
                print(pred_token_idx.device)
                if generated_ids[-1] == tokenizer.eos_token_id:
                    break
                other_time += time.time()

            append_time += time.time()

            input_ids = pred_token_idx

        generate_time += time.time()

        print(
            f"{prompt_index=}, {len(input_ids)=}, {pastkv_time=:.2f}, {model_time=:.2f}, {logit_time=:.2f}, {append_time=:.2f}, {other_time=:.2f}, {generate_time=:.2f}"
        )
        all_time.append(generate_time)
        # print(generated_ids)
        generated_text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
            spaces_between_special_tokens=False,
        ).strip()

    return generated_text, input_lengths, sum(all_time)


@torch.no_grad()
def streaming_inference(
    model, model_name, tokenizer, graphrag_data, log_file, max_gen_len=1000
):
    if "llama" in model_name.lower():
        preamble = llama_preamble
        query = llama_query
    elif "mistral" in model_name.lower():
        preamble = mistral_preamble
        query = mistral_query
    else:
        raise NotImplementedError

    all_labels = []
    data = []
    all_time = []
    all_input_lengths = []
    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        question = item["question"]
        context = item["context"][:8]
        answer = item["answer"]

        sub_prompts = []

        context_str_1 = "Graph Retrieval Part 1:\n" + "".join(
            ["".join(kg_seqs) for kg_seqs in context[:4]]
        )
        context_str_2 = "Graph Retrieval Part 2:\n" + "".join(
            ["".join(kg_seqs) for kg_seqs in context[4:]]
        )

        sub_prompts.append(preamble + context_str_1)
        query_ = query.format(question=question)
        sub_prompts.append(context_str_2 + query_)

        print("context_str_1", len(context_str_1))
        print("context_str_2", len(context_str_2))

        generate, input_lengths, generate_time = greedy_generate(
            model, tokenizer, sub_prompts, max_gen_len
        )

        all_time.append(generate_time)
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)
        all_input_lengths.append(sum(input_lengths))

        print_text(f"question_{i}: {question}\n", color="blue")
        print_text(f"response_{i}: {generate}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        print_text(f"label_{i}: {label}\n", color="red")
        print_text(f"accuracy_{i}: {accuracy}\n", color="green")
        print_text(f"generate_time_{i}: {generate_time}\n", color="yellow")
        print_text(f"avg_generate_time_{i}: {np.average(all_time)}\n", color="yellow")
        print_text(f"input_lengths_{i}: {input_lengths}\n", color="yellow")
        print_text(
            f"avg_input_lengths_{i}: {np.average(all_input_lengths)}\n", color="yellow"
        )

        item["preamble"] = preamble
        item["query"] = query_
        item["answer"] = answer
        item["generated"] = generate
        item["label"] = label
        item["prompt"] = sub_prompts if i % 20 == 0 else None
        item["accuracy"] = accuracy
        item["generate_time"] = generate_time
        item["avg_generate_time"] = np.average(all_time)
        item["input_lengths"] = input_lengths
        item["avg_input_lengths"] = np.average(all_input_lengths)

        data.append(item)
        save_to_json(file_path=log_file, data=data)

    data.append(
        {
            "accuracy": get_accuracy(all_labels),
            "average_time": np.average(all_time[3:]),
            "average_input_lengths": np.average(all_input_lengths),
            "sample_num": len(graphrag_data),
            "max_tokens": max_gen_len,
        }
    )
    print_text(f"{data[-1]}\n", color="yellow")
    save_to_json(file_path=log_file, data=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name_or_path", type=str, default="lmsys/vicuna-13b-v1.3"
    )
    parser.add_argument("--data_file", type=str, default="data/")
    parser.add_argument("--enable_streaming", action="store_true")
    parser.add_argument("--start_size", type=int, default=4)
    parser.add_argument("--recent_size", type=int, default=100)
    parser.add_argument("--max_gen_len", type=int, default=20)
    parser.add_argument("--num", type=int, default=-1)
    args = parser.parse_args()

    model_name_or_path = args.model_name_or_path
    model_name = args.model_name_or_path.split("/")[-1]

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        # for efficiency:
        # device_map="auto",
        device_map={"": 0},
        torch_dtype=torch.float16,
        # `attention_sinks`-specific arguments:
        attention_sink_size=args.start_size,
        attention_sink_window_size=args.recent_size,  # <- Low for the sake of faster generation
        use_flash_attention_2=True,
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=False)

    if "mistral" in model_name.lower():
        model.config.sliding_window = 1

    data_file = args.data_file
    if "dragonball" in data_file.lower():
        checkanswer = checkanswer_rougel
        get_accuracy = get_accuracy_rougel

    file_name = data_file.split("/")[-1]
    create_dir(f"./log/{args.start_size}_{args.recent_size}/{model_name}")
    log_file = f"./log/{args.start_size}_{args.recent_size}/{model_name}/{file_name[:-5]}_{get_date_now()}.json"

    data = read_json(file_path=data_file)
    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)
    data = data[:num]

    streaming_inference(
        model,
        model_name,
        tokenizer,
        data,
        log_file,
        args.max_gen_len,
    )
