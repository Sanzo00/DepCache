import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np

# import sys
# import json
import torch

# import json
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from depattn.prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)
from utils import read_json


def get_token_ranges(input_ids_list):
    token_length = [0] + [x.shape[1] for x in input_ids_list]
    prefix_sum = np.cumsum(token_length)
    return prefix_sum


def process_attention_matrices(attentions, tokenizer, decoded_text):
    # attention: Tuple of torch.FloatTensor (one for each layer) of shape (batch_size, num_heads, sequence_length, sequence_length)
    processed_matrices = []
    sequence_lengths = []
    for token_attn in attentions:
        # last layer
        attn_matrix = token_attn[-1]
        # print("attention_matrix shape", attn_matrix.shape)
        attn_matrix = attn_matrix.squeeze(0).sum(dim=0)
        # print(attn_matrix.shape)
        attn_matrix = attn_matrix.detach().cpu().numpy()
        processed_matrices.append(attn_matrix)
        sequence_lengths.append(attn_matrix.shape[1])

    return processed_matrices, sequence_lengths


import matplotlib.pylab as pylab


def create_attention_visualization(
    attn_matrix,
    token_ranges,
    output_path,
    format="pdf",
    top_bar=0.05,
):

    params = {
        "axes.labelsize": "11",
        "xtick.labelsize": "10",
        "ytick.labelsize": "10",
        "lines.linewidth": 1,
        "legend.fontsize": "10",
        "figure.figsize": "4, 3.5",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    # print(plt.rcParams.keys())
    pylab.rcParams.update(params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    # delete the preamble and task attention
    # print(token_ranges)

    # start, end = token_ranges[1], token_ranges[-2]
    # attn_matrix = attn_matrix[start:end, start:end]
    # token_ranges = token_ranges[1:-1]

    mask = np.triu(np.ones_like(attn_matrix), k=1)
    attn_matrix = np.where(mask == 1, 0, attn_matrix)

    intra_attn = 0
    for start, end in zip(token_ranges, token_ranges[1:]):
        intra_attn += attn_matrix[start:end, start:end].sum()
    all_attn = attn_matrix.sum()
    intra_attn_ratio = intra_attn / all_attn

    attn_matrix = np.where(mask == 1, np.nan, attn_matrix)

    # plt.figure(figsize=(5, 4))
    plt.figure()

    # cbar.ax.set_title("Attention Value", fontsize=10)

    # 获取当前轴
    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # top_bar = 0.05
    norm = Normalize(vmin=0, vmax=top_bar)
    heatmap = plt.imshow(attn_matrix, aspect="auto", norm=norm, cmap="viridis")
    # cbar = plt.colorbar(heatmap, fraction=0.15, pad=0.04)
    # cbar = plt.colorbar(heatmap)
    # 更新 colorbar 的范围和刻度
    cbar = plt.colorbar(heatmap)
    cbar.set_ticks(np.linspace(0, top_bar, 6))
    cbar.outline.set_visible(False)

    total_height, total_width = attn_matrix.shape
    xticks = np.linspace(0, total_height, num=10, dtype=int)
    yticks = np.linspace(0, total_height, num=10, dtype=int)
    plt.xticks(xticks, labels=[str(int(x)) for x in xticks], rotation=90)
    plt.yticks(yticks, labels=[str(int(y)) for y in yticks])

    plt.xlabel("Input Tokens", labelpad=2)
    plt.ylabel("Input Tokens", labelpad=2)

    # for i in range(len(token_ranges) - 1):
    #     start, end = token_ranges[i], token_ranges[i + 1]
    #     rect = Rectangle(
    #         (start, start),
    #         end - start,
    #         end - start,
    #         fill=False,
    #         color="red",
    #         linewidth=3,
    #     )
    #     plt.gca().add_patch(rect)

    plt.tight_layout()

    save_path = f"{output_path}_{intra_attn_ratio:.2f}_{top_bar}.{format}"
    plt.savefig(save_path, dpi=500, bbox_inches="tight", pad_inches=0, format=format)
    print("save to", save_path)

    print("save to", save_path)
    plt.close()


def encode(tokenizer, x):
    return tokenizer(x, return_tensors="pt").input_ids


import random


def data_process(tokenizer, preamble, query, item, ent=4, pruning=30, block_len=200):
    # data = read_json(data_file)

    # filter_data = []

    # step1. filter short subgraph (edge less than pruning) in item[context]
    filter_context = [x for x in item["context"] if len(x) >= pruning]
    # print(f"{len(item['context'])= } {len(filter_context)=}")
    item["context"] = filter_context
    if len(filter_context) < ent:
        return None

    for x in item["context"]:
        assert len(x) >= pruning

    # context_list = ["".join(c) for c in context]
    # prompt_block = [preamble] + context_list + [task]
    # from tqdm import tqdm

    # for item in tqdm(filter_data, total=len(filter_data), desc="process data"):
    context = item["context"]
    context_list = ["".join(c) for c in context]

    # step2: compute the input_ids of item['context'], and filter short one (less than block_len)
    input_ids_list = []
    for block in context_list:
        x = encode(tokenizer, block)
        if x.shape[-1] >= block_len:
            input_ids_list.append(x[:, :block_len])

    if len(input_ids_list) < ent:
        return None

    # step3: random select
    random.seed(2000)
    input_ids_list = random.sample(input_ids_list, ent)
    item["input_ids_list"] = input_ids_list

    # step4: construct the input_ids
    question = item["question"]
    task = query.format(question=question)
    prompt_input_ids = encode(tokenizer, preamble)
    task_input_ids = encode(tokenizer, task)
    all_input_ids = [prompt_input_ids] + input_ids_list + [task_input_ids]
    input_ids = torch.cat(all_input_ids, dim=-1)
    item["input_ids"] = input_ids

    token_ranges = get_token_ranges(all_input_ids)
    item["token_ranges"] = token_ranges
    # print(token_ranges)
    # print(filter_data[0].keys())

    return item


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_file",
        type=str,
        default="rgb_ent80_pruning30.json",
        help="Input JSON file path",
    )

    parser.add_argument(
        "--model", type=str, default="/home/hdd/model/Meta-Llama-3-8B-Instruct"
    )

    parser.add_argument("--device", type=str, default="cuda:1")

    parser.add_argument("--ent", type=int, default=4)
    parser.add_argument("--pruning", type=int, default=30)
    parser.add_argument("--block_len", type=int, default=200)

    return parser.parse_args()


def init_tokenizer_model(model_path: str, device):
    if "llama" in model_path.lower():
        preamble = llama_preamble
        query = llama_query
    elif "mistral" in model_path.lower():
        preamble = mistral_preamble
        query = mistral_query
    elif "qwen" in model_path.lower():
        preamble = qwen_preamble
        query = qwen_query
    else:
        raise NotImplementedError

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        attn_implementation="eager",
    ).to(device)

    return tokenizer, model, preamble, query


def main():
    # logging.basicConfig(
    #     level=logging.INFO,
    #     format="%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s",
    # )
    args = parse_arguments()
    print(args)
    ent = args.ent
    pruning = args.pruning
    block_len = args.block_len

    tokenizer, model, preambel, query = init_tokenizer_model(args.model, args.device)

    data = read_json(args.input_file)

    # ids = {
    #     300: [181, 189, 195, 197, 199, 283,],
    #     400: [83, 89, 105, 203, 282,],
    #     # 600: [203, ],
    # }
    # 300_7_0.37_0.03.pdf

    # for block_len_, id_ in ids.items():
    #     block_len = block_len_

    for item in tqdm(data[:], desc="Processing questions"):
        # if item['id'] not in id_:
        #     continue

        item = data_process(tokenizer, preambel, query, item, ent, pruning, block_len)

        if item is None:
            # print(item['id'], 'process is None.')
            continue

        id = item["id"]
        input_ids = item["input_ids"]
        token_ranges = item["token_ranges"]

        output = model.generate(
            input_ids.to(args.device),
            max_length=input_ids.shape[1] + 10,
            output_attentions=True,
            output_hidden_states=True,
            return_dict_in_generate=True,
            do_sample=False,
            temperature=0,
        )

        # sequences = output.sequences
        attentions = output.attentions

        attn_matrix = attentions[0][-1].squeeze(0).sum(dim=0).detach().cpu().numpy()

        # print(f"{attn_matrix.shape=}")

        if not os.path.exists(f"./pdf/{args.block_len}"):
            os.makedirs(f"./pdf/{args.block_len}")

        output_path = f"./pdf/{block_len}/{id}"

        create_attention_visualization(
            attn_matrix,
            # sequence_lengths,
            token_ranges,
            output_path,
            top_bar=0.05,
        )

        create_attention_visualization(
            attn_matrix,
            # sequence_lengths,
            token_ranges,
            output_path,
            top_bar=0.03,
        )

        torch.cuda.empty_cache()  # Manually release memory from GPU


if __name__ == "__main__":
    main()
