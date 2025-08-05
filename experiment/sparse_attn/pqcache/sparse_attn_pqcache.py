import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from datasets import load_dataset
from h2o_method.h2o_attention import H2OLlamaAttention, H2OLlamaForCausalLM
from loguru import logger
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from vq_method.llama31_patch import VQLlama31ForCausalLM
from vq_method.llama_patch import VQLlamaForCausalLM
from vq_method.mistral_patch import VQMistralForCausalLM
from vq_method.retrieval_based.pq_search import initialize_objects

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


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    compressor_choices = ["h2o", "original", "no_drop_lb", "pq_search", "sparq_f"]
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=[
            "llama-7b",
            "llama2-7b-chat-4k",
            "llama2-7b-32K",
            "mistral-7b-Instruct-32k",
            "llama-3.1",
            "longchat-v1.5-7b-32k",
            "xgen-7b-8k",
            "internlm-7b-8k",
            "chatglm2-6b",
            "chatglm2-6b-32k",
            "chatglm3-6b-32k",
            "vicuna-v1.5-7b-16k",
            "Mistral-7B-Instruct-v0.3",
            "Meta-Llama-3-8B-Instruct",
        ],
    )
    parser.add_argument("--e", action="store_true", help="Evaluate on LongBench-E")
    parser.add_argument("--compress_ratio", type=float, default=1)
    parser.add_argument("--important_ratio", type=float, default=0)
    parser.add_argument("--recent_ratio", type=float, default=1)
    parser.add_argument("--enable_vq_cache", action="store_true")
    parser.add_argument("--enable_h2o_cache", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--sink-size", type=int, default=2)
    parser.add_argument("--keyformer_mode", type=int, default=0)
    parser.add_argument("--drop_ratio", type=float, default=0)
    parser.add_argument("--exp_name", type=str, default="dafault_exp")
    parser.add_argument("--preserve_layer", type=int, default=0)
    parser.add_argument("--score_func", type=str, default="sum")
    parser.add_argument(
        "--compressor", type=str, default="off", choices=compressor_choices
    )
    parser.add_argument("--threshold", type=float, default=1)
    parser.add_argument("--n_subvec_per_head", type=int, default=0)
    parser.add_argument("--n_subbits", type=int, default=0)
    parser.add_argument("--topr", type=int, default=32)
    parser.add_argument("--recent_size", type=int, default=32)
    parser.add_argument("--gqa", type=str, default="True")
    parser.add_argument("--sparq_mean_v_trick", type=str, default="False")
    parser.add_argument("--max_iter", type=int, default=0)
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Whether to use 16-bit (mixed) precision (through NVIDIA apex) instead of 32-bit",
    )
    parser.add_argument("--dp", action="store_true", help="whether data parallel")
    parser.add_argument("--pp-size", type=int, choices=[1, 2, 4, 8])
    parser.add_argument("--test_mode", action="store_true")
    parser.add_argument("--num", type=int, default=-1)
    return parser.parse_args(args)


def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response


def get_pred(
    args,
    model,
    tokenizer,
    rank,
    world_size,
    graphrag_data,
    max_gen,
    model_name,
    model2path,
    out_path,
):
    data_idx = None
    device = model.device

    min_ctx_length = 100000
    max_ctx_length = 0
    line_num = 0
    all_time_elapsed = 0
    all_tt2t = 0
    all_token_generated = 0
    all_labels = []
    data = []
    all_time = []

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

    # 断点续跑
    if not os.path.exists(out_path):
        line_num = 0
    else:
        existing_data = read_json(file_path=out_path)
        # 只保留已完成样本，不包含最后 summary
        completed_data = [x for x in existing_data if isinstance(x, dict) and "id" in x]
        line_num = len(completed_data)
        data.extend(completed_data)  # 加入跳过的样本
        print_text(f"检测到已有输出文件，准备跳过前 {line_num} 条数据。\n", color="red")

    if line_num == len(graphrag_data):
        print_text(f"所有数据已处理完毕，跳过后续处理。\n", color="red")
        return

    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        if i < line_num:
            continue

        if data_idx is not None and i != (data_idx - 1):
            continue

        question = item["question"]
        context = item["context"][:8]
        answer = item["answer"]

        context_str = "".join(["".join(kg_seqs) for kg_seqs in context])
        knowledge_sequences_str = context_str

        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        tokenized_prompt = tokenizer(
            prompt, truncation=False, return_tensors="pt"
        ).input_ids[0]

        original_token_cnt = len(tokenized_prompt)

        input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]
        min_ctx_length = min(min_ctx_length, context_length)
        max_ctx_length = max(max_ctx_length, context_length)

        begin_gen = time.perf_counter()
        output = model.generate(
            input_ids=input.input_ids,
            attention_mask=input.attention_mask,
            pad_token_id=tokenizer.eos_token_id,
            max_new_tokens=max_gen,
            num_beams=1,
            do_sample=False,
            temperature=1.0,
        )[0]
        end_gen = time.perf_counter()
        time_gen = end_gen - begin_gen
        all_token_generated += output[context_length:].shape[0]

        if args.enable_h2o_cache:
            for name, m in model.named_modules():
                if isinstance(m, H2OLlamaAttention):
                    m._clean_cache()

        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)

        if data_idx is not None and i == (data_idx - 1):
            print("output:", pred)
            exit()

        all_time.append(time_gen)
        label = checkanswer(pred, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        print_text(f"question_{i}: {question}\n", color="blue")
        print_text(f"response_{i}: {pred}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        print_text(f"label_{i}: {label}\n", color="red")
        print_text(f"accuracy_{i}: {accuracy}\n", color="green")
        print_text(f"generate_time_{i}: {time_gen}\n", color="yellow")
        print_text(f"avg_generate_time_{i}: {np.average(all_time)}\n", color="yellow")

        item["preamble"] = preamble
        item["query"] = query_
        item["answer"] = answer
        item["generated"] = pred
        item["label"] = label
        item["prompt"] = prompt
        item["accuracy"] = accuracy
        item["generate_time"] = time_gen
        item["avg_generate_time"] = np.average(all_time)

        data.append(item)
        save_to_json(file_path=out_path, data=data)

    data.append(
        {
            "accuracy": get_accuracy(all_labels),
            "average_time": np.average(all_time[3:]),
            "sample_num": len(graphrag_data),
            "max_tokens": max_gen,
        }
    )
    print_text(f"{data[-1]}\n", color="yellow")
    save_to_json(file_path=out_path, data=data)
    print("minimum length is ", min_ctx_length, "maximum", max_ctx_length)
    print(
        "It takes",
        all_time_elapsed,
        "s to generate",
        all_token_generated,
        "tokens. tt2t is ",
        all_tt2t,
    )


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(args, path, model_name, device, pp_size=1):
    if "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
        model = model.half().eval().to(device)
    elif "mistral" in model_name or "Mistral-7B-Instruct-v0.3" in model_name:
        config = AutoConfig.from_pretrained(path)
        config.recent_ratio = args.recent_ratio
        config.compress_ratio = args.compress_ratio
        config.important_ratio = args.important_ratio
        config.pp_size = pp_size
        config.sink_size = args.sink_size
        config.keyformer_mode = args.keyformer_mode == 1
        config.drop_ratio = args.drop_ratio
        config.preserve_layer = args.preserve_layer
        config.score_func = args.score_func
        config.compressor = args.compressor
        config.threshold = args.threshold
        config.n_subvec_per_head = args.n_subvec_per_head
        config.n_subbits = args.n_subbits
        config.topr = args.topr
        config.gqa = args.gqa == "True"
        config.mean_v_trick = args.sparq_mean_v_trick == "True"
        config.max_iter = args.max_iter
        config.device = torch.device("cuda:0")

        if config.compressor == "pq_search":
            config.max_seq_len = 33000
            config.cache_block_size = 128
            config.global_cache_size = 4096
            config.cache_topk = 32
            initialize_objects(config, model="mistral")

        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True, config=config)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = VQMistralForCausalLM.from_pretrained(path, config=config)
        model = model.half().eval()
    elif "llama" in model_name and "2." in model_name:
        config = AutoConfig.from_pretrained(path)
        config.compress_ratio = args.compress_ratio
        config.important_ratio = args.important_ratio
        config.pp_size = pp_size
        config.sink_size = args.sink_size
        config.keyformer_mode = args.keyformer_mode == 1
        config.drop_ratio = args.drop_ratio
        config.preserve_layer = args.preserve_layer
        config.score_func = args.score_func
        config.compressor = args.compressor
        config.threshold = args.threshold
        config.n_subvec_per_head = args.n_subvec_per_head
        config.n_subbits = args.n_subbits
        config.topr = args.topr
        config.gqa = args.gqa == "True"
        config.max_iter = args.max_iter
        config.device = torch.device("cuda:0")
        config.mean_v_trick = args.sparq_mean_v_trick == "True"
        config.recent_ratio = args.recent_ratio
        if args.enable_vq_cache:
            config.compress_ratio = args.compress_ratio
            config.important_ratio = args.important_ratio
        elif args.enable_h2o_cache:
            config.hh_ratio = args.important_ratio

        if config.compressor == "pq_search":
            config.max_seq_len = 32768
            config.cache_block_size = 128
            config.global_cache_size = 4096
            config.cache_topk = 32
            initialize_objects(config, model=model_name)
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        if args.enable_vq_cache:
            model = VQLlamaForCausalLM.from_pretrained(path, config=config)
        elif args.enable_h2o_cache:
            model = H2OLlamaForCausalLM.from_pretrained(path, config=config)
        model = model.half().eval().to(device)
    elif "Meta-Llama-3-8B-Instruct" in model_name:
        config = AutoConfig.from_pretrained(path)
        config.compress_ratio = args.compress_ratio
        config.important_ratio = args.important_ratio
        config.pp_size = pp_size
        config.sink_size = args.sink_size
        config.keyformer_mode = args.keyformer_mode == 1
        config.drop_ratio = args.drop_ratio
        config.preserve_layer = args.preserve_layer
        config.score_func = args.score_func
        config.compressor = args.compressor
        config.threshold = args.threshold
        config.n_subvec_per_head = args.n_subvec_per_head
        config.n_subbits = args.n_subbits
        config.topr = args.topr
        config.gqa = args.gqa == "True"
        config.max_iter = args.max_iter
        config.device = torch.device("cuda:0")
        config.mean_v_trick = args.sparq_mean_v_trick == "True"
        config.recent_ratio = args.recent_ratio
        if args.enable_vq_cache:
            config.compress_ratio = args.compress_ratio
            config.important_ratio = args.important_ratio
        elif args.enable_h2o_cache:
            config.hh_ratio = args.important_ratio

        if config.compressor == "pq_search":
            config.max_seq_len = 70000
            config.cache_block_size = 128
            config.global_cache_size = 4096
            config.cache_topk = 32
            initialize_objects(config, model=model_name)
        tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        if args.enable_vq_cache:
            model = VQLlama31ForCausalLM.from_pretrained(path, config=config)
        elif args.enable_h2o_cache:
            model = H2OLlamaForCausalLM.from_pretrained(path, config=config)
        model = model.half().eval()
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import load_model

        replace_llama_attn_with_flash_attn()
        model, _ = load_model(
            path,
            device="cpu",
            num_gpus=0,
            load_8bit=False,
            cpu_offloading=False,
            debug=False,
        )
        model = model.bfloat16()
        tokenizer = AutoTokenizer.from_pretrained(
            path, trust_remote_code=True, use_fast=False
        )
        model = model.half().eval().to(device)

    return model, tokenizer


def get_config_str_list(args):
    if args.compressor in ["original"]:
        config_str = ["original"]
    if args.compressor in ["pq_search", "infllm"]:
        config_str = [
            f"budget_{args.compress_ratio}",
            f"rec_{args.recent_ratio}",
            f"sink_{args.sink_size}",
            f"mode_{args.compressor}",
            f"gqa_{args.gqa}",
            f"subvec_{args.n_subvec_per_head}",
            f"subbit_{args.n_subbits}",
            f"max_iter_{args.max_iter}",
        ]
    if args.compressor in ["sparq", "sparq_f"]:
        config_str = [
            f"budget_{args.compress_ratio}",
            f"rec_{args.recent_ratio}",
            f"sink_{args.sink_size}",
            f"mode_{args.compressor}",
            f"gqa_{args.gqa}",
            f"topr_{args.topr}",
            f"mean_v_trick_{args.sparq_mean_v_trick}",
        ]
    elif args.compressor in ["only_h2o_hw", "only_h2o_lw", "no_drop_vb"]:
        config_str = [
            f"threshold_{args.threshold}",
            f"score_{args.score_func}",
            f"mode_{args.compressor}",
            f"sink_{args.sink_size}",
        ]
    elif args.compressor in ["off", "vq_h2o", "no_drop_lb", "snapkv", "h2o"]:
        config_str = [
            f"budget_{args.compress_ratio}",
            f"topk_{args.important_ratio}",
            f"rec_{args.recent_ratio}",
            f"sink_{args.sink_size}",
            f"gumbel_{args.keyformer_mode}",
            f"drop_{args.drop_ratio}",
            f"mode_{args.compressor}",
            f"skip_layer_{args.preserve_layer}",
            f"score_{args.score_func}",
            f"gqa_{args.gqa}",
        ]
    return config_str


if __name__ == "__main__":
    seed_everything(42)
    args = parse_args()
    assert args.enable_vq_cache + args.enable_h2o_cache == 1
    world_size = torch.cuda.device_count()
    model2path = json.load(open("config/model2path.json", "r"))
    model_name = args.model

    dataset2path = json.load(open("config/dataset2path.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))

    if not os.path.exists("pred"):
        os.makedirs("pred")

    device = torch.device("cuda:0")
    model, tokenizer = load_model_and_tokenizer(
        args, model2path[model_name], model_name, device, args.pp_size
    )
    exp_name = args.exp_name
    if exp_name == "acc":
        datasets = [
            "rgb_en",
            "rgb_en_fact",
            "rgb_en_int",
            "multihop_inference_query",
            "dragonball_Summary_Question",
            "dragonball_Summarization_Question",
        ]
    elif exp_name == "ttft":
        datasets = ["rgb_ttft", "multihop_ttft", "dragonball_ttft"]
    elif exp_name == "test":
        datasets = ["rgb_en"]
    else:
        raise NotImplementedError(f"exp_name {exp_name} not implemented")

    for dataset in datasets:
        print(f"正在处理数据集: {dataset}")
        data_file = dataset2path[dataset]
        if not os.path.exists(data_file):
            raise FileNotFoundError(f"Data file {data_file} does not exist.")

        if "dragonball" in data_file.lower():
            checkanswer = checkanswer_rougel
            get_accuracy = get_accuracy_rougel

        data = read_json(file_path=data_file)
        print(f"load from {data_file}")
        num = min(args.num, len(data)) if args.num > 0 else len(data)
        data = data[:num]

        if not os.path.exists(f"pred/{model_name}"):
            os.makedirs(f"pred/{model_name}")
        if not os.path.exists(f"pred/{model_name}/{dataset}"):
            os.makedirs(f"pred/{model_name}/{dataset}")
        if not os.path.exists(f"pred/{model_name}/{dataset}/{exp_name}"):
            os.makedirs(f"pred/{model_name}/{dataset}/{exp_name}")
        config_str_list = get_config_str_list(args)
        if args.enable_h2o_cache:
            out_path = f"pred/{model_name}/{dataset}/{exp_name}/h2o_hh_{args.important_ratio}_recent_{args.recent_ratio}.jsonl"
        elif args.enable_vq_cache:
            out_path = f"pred/{model_name}/{dataset}/{exp_name}/{'_'.join(config_str_list)}.jsonl"

        max_gen = dataset2maxlen[dataset]
        get_pred(
            args,
            model,
            tokenizer,
            0,
            world_size,
            data,
            max_gen,
            model_name,
            model2path,
            out_path,
        )
