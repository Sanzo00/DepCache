import argparse
import random
from itertools import takewhile
from typing import List

import matplotlib.pylab as pylab
import matplotlib.pyplot as plt
import numpy as np
import torch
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
from utils import create_dir, read_json


def encode(tokenizer, x, special=False):
    return tokenizer(x, return_tensors="pt", add_special_tokens=special).input_ids


def decode(tokenizer, input_ids):
    decoded_text = tokenizer.decode(input_ids)
    return decoded_text


def common_prefix_length(list1, list2):
    len = 0
    for x, y in zip(list1, list2):
        if x != y:
            break
        len += 1
    return len


def get_token_ranges(input_ids_list):
    token_length = [0] + [x.shape[1] for x in input_ids_list]
    prefix_sum = np.cumsum(token_length)
    return prefix_sum


def plot_stack_bar(
    plot_params, my_params, Y, labels, xlabel, ylabel, xticks=None, figpath=None
):
    # print(plt.rcParams.keys())
    pylab.rcParams.update(plot_params)  # 更新自己的设置
    plt.rcParams["pdf.fonttype"] = 42

    width = my_params["bar_width"]
    colors = my_params["colors"]
    # hatchs = my_params['hatchs']

    # fig,
    _, ax = plt.subplots()

    n = len(Y[0])
    ind = np.arange(n)

    pre_bottom = np.zeros_like(Y[0])
    # print(Y)

    for i, y in enumerate(Y):
        plt.bar(
            ind,
            y,
            width,
            color=colors[i],
            label=labels[i],
            bottom=pre_bottom,
            # linewidth=plot_params["lines.linewidth"],
            # edgecolor=colors[i],
            linewidth=0,
            edgecolor=None,
        )
        pre_bottom += y

    # plt.xticks(np.arange(n), xticks, rotation=0)
    # ax.set_xticks(np.arange(n), xticks, rotation=0)
    xticks = list(range(0, n, 4))
    if xticks[-1] != n - 1:
        xticks.append(n - 1)
    # print(xticks)
    # ax.set_xticks(xticks, [f"{x//1024}k" if x > 0 else "0" for x in xticks], rotation=0)

    ax.set_xticks(xticks, xticks, rotation=0)

    ax.set_yticks(
        np.linspace(0, 100, 5, dtype=int), np.linspace(0, 100, 5, dtype=int), rotation=0
    )

    # plt.tick_params(axis='both', length=0)
    ax.tick_params(axis="x", pad=5)
    # max_y = max(np.sum(Y[0:, :], axis=0))
    ax.set_ylim(0, 100)
    ax.set_xlim(0 - width / 2, 31 + width / 2)
    # ax.grid(True, axis='y')

    plt.legend(
        labels,
        ncol=my_params["ncol"],
        bbox_to_anchor=my_params["anchor"],
        columnspacing=my_params["columnspacing"],
        labelspacing=my_params["labelspacing"],
        handletextpad=my_params["handletextpad"],
        handleheight=my_params["handleheight"],
        handlelength=my_params["handlelength"],
    )

    plt.xlabel(xlabel, labelpad=1)
    plt.ylabel(ylabel)

    # axes = plt.gca()
    ax.spines[["right", "top"]].set_visible(True)
    ax.tick_params(bottom=True, left=True)  # x,y轴的刻度线

    ax.spines["bottom"].set_linewidth(plot_params["lines.linewidth"])
    ax.spines["left"].set_linewidth(plot_params["lines.linewidth"])
    ax.spines["right"].set_linewidth(plot_params["lines.linewidth"])
    ax.spines["top"].set_linewidth(plot_params["lines.linewidth"])

    if figpath:
        figpath = figpath.replace(":", "_")
    else:
        figpath = "plot.pdf"
    plt.savefig(figpath, dpi=1000, bbox_inches="tight", pad_inches=0, format="pdf")
    print(figpath, "is plot.")
    plt.close()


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


def compute_attention(
    model, tokenizer, system: str, context: List[str], query: str, subgraph_only=True
):
    input_ids = []
    # all_input_ids = []
    for i, text in enumerate([system] + context + [query]):
        text_input_ids = encode(tokenizer, text, special=(i == 0))
        input_ids.append(text_input_ids)

    token_ranges = get_token_ranges(input_ids)

    prefix_mask_len = []

    if subgraph_only:
        subgraph_input_ids = input_ids[1:-1]
        for i, ids in enumerate(subgraph_input_ids):
            curr_input_ids = ids[0].tolist()
            mask_len = [
                common_prefix_length(curr_input_ids, subgraph_input_ids[j][0].tolist())
                for j in range(0, i)
            ]
            prefix_mask_len.append(mask_len)
    else:

        for i, ids in enumerate(input_ids):
            curr_input_ids = ids[0].tolist()
            mask_len = [
                common_prefix_length(curr_input_ids, input_ids[j][0].tolist())
                for j in range(0, i)
            ]
            prefix_mask_len.append(mask_len)

        print(prefix_mask_len)

    input_ids = torch.cat(input_ids, dim=1).to(model.device)

    input_ids_num = input_ids.shape[1]
    output = model.generate(
        input_ids,
        max_length=input_ids_num + 1,
        output_attentions=True,
        output_hidden_states=True,
        return_dict_in_generate=True,
        do_sample=False,
        temperature=0,
    )

    prefill_attention = output.attentions[0]
    decode_attention = output.attentions[1:]

    subgraph_start, subgraph_end = token_ranges[1], token_ranges[-2]

    prefill_attention_cpu = []
    for layer_attn in prefill_attention:
        layer_attn_cpu = layer_attn.squeeze(0).detach().cpu().numpy()
        prefill_attention_cpu.append(
            layer_attn_cpu[
                ..., subgraph_start:subgraph_end, subgraph_start:subgraph_end
            ]
            if subgraph_only
            else layer_attn_cpu
        )
        # print(layer_attn_cpu.shape, prefill_attention_cpu[-1].shape)

    if subgraph_only:
        token_ranges = token_ranges[1:-1] - subgraph_start

    return prefill_attention_cpu, token_ranges, prefix_mask_len


def compute_intra_attention_ratio(attn_matrix, token_ranges, prefix_mask_len=None):
    rows, cols = attn_matrix[0].shape[-2:]
    assert rows == cols == token_ranges[-1]
    mask = np.triu(np.ones_like(attn_matrix[0], dtype=bool), k=1)
    for layer_attn in attn_matrix:
        assert np.allclose(layer_attn[mask], 0)
    print(
        f"layer num {len(attn_matrix)} one layer attention shape {attn_matrix[0].shape=}"
    )

    attenton_ratio = []
    for i, layer_attn in enumerate(attn_matrix):
        one_layer_attention_ratio = []
        for j, head_attn in enumerate(layer_attn):
            mask = np.triu(np.ones_like(head_attn, dtype=bool), k=1)
            assert np.allclose(head_attn[mask], 0)
            assert head_attn.min() >= 0 and head_attn.max() <= 1
            attn_sum = head_attn.sum()
            attn_intra = 0
            for start, end in zip(token_ranges, token_ranges[1:]):
                attn_intra += head_attn[start:end, start:end].sum()

            # compute the dependency between path
            if prefix_mask_len is not None:
                for k, (start, end) in enumerate(zip(token_ranges, token_ranges[1:])):
                    for p_idx, len_ in enumerate(prefix_mask_len[k]):

                        prefix_row_start = start
                        prefix_row_end = start + len_
                        prefix_col_start = token_ranges[p_idx]
                        prefix_col_end = token_ranges[p_idx + 1]

                        unprefix_row_start = start + len_
                        unprefix_row_end = end
                        unprefix_col_start = token_ranges[p_idx]
                        unprefix_col_end = token_ranges[p_idx] + len_

                        # prefix attention
                        attn_intra += head_attn[
                            prefix_row_start:prefix_row_end,
                            prefix_col_start:prefix_col_end,
                        ].sum()

                        # unprefix attention
                        attn_intra += head_attn[
                            unprefix_row_start:unprefix_row_end,
                            unprefix_col_start:unprefix_col_end,
                        ].sum()

            assert attn_sum > 0, f"{attn_sum=}"
            # attn_intra_ratio = attn_intra / attn_sum if attn_sum > 0 else 0
            attn_intra_ratio = attn_intra / attn_sum
            one_layer_attention_ratio.append(attn_intra_ratio)
        attenton_ratio.append(one_layer_attention_ratio)
        # print(f'layer {i} head {j} intra attention ratio {attn_intra_ratio:.3f}')
        # print(f"avg layer {i} attention {np.mean(one_layer_attention_ratio)}")
    return attenton_ratio


def compute_redudent_attention_ratio(attn_matrix, token_ranges, prefix_mask_len=None):
    rows, cols = attn_matrix[0].shape[-2:]
    assert rows == cols == token_ranges[-1]
    mask = np.triu(np.ones_like(attn_matrix[0], dtype=bool), k=1)
    for layer_attn in attn_matrix:
        assert np.allclose(layer_attn[mask], 0)
    print(
        f"layer num {len(attn_matrix)} one layer attention shape {attn_matrix[0].shape=}"
    )

    attenton_ratio = []
    for i, layer_attn in enumerate(attn_matrix):
        one_layer_attention_ratio = []
        for j, head_attn in enumerate(layer_attn):
            mask = np.triu(np.ones_like(head_attn, dtype=bool), k=1)
            assert np.allclose(head_attn[mask], 0)
            assert head_attn.min() >= 0 and head_attn.max() <= 1

            attn_dep = 0
            attn_self = 0

            # redundent attention include two part:
            # part1. attention between the path
            # path2. the shared common prefix attention
            # for simple compute, wo sum the non-redundent attention

            # compute the dependency inner path
            for start, end in zip(token_ranges, token_ranges[1:]):
                attn_dep += head_attn[start:end, start:end].sum()
                attn_self += head_attn[start:end, start:end].sum()

            # Minus the attention of the longest common prefix
            if prefix_mask_len is not None:
                for k, (start, end) in enumerate(zip(token_ranges, token_ranges[1:])):
                    if len(prefix_mask_len[k]) == 0:
                        continue
                    max_len = max(prefix_mask_len[k])
                    attn_self -= head_attn[
                        start : start + max_len, start : start + max_len
                    ].sum()

            if prefix_mask_len is not None:
                for k, (start, end) in enumerate(zip(token_ranges, token_ranges[1:])):
                    for p_idx, len_ in enumerate(prefix_mask_len[k]):

                        prefix_row_start = start
                        prefix_row_end = start + len_
                        prefix_col_start = token_ranges[p_idx]
                        prefix_col_end = token_ranges[p_idx + 1]

                        unprefix_row_start = start + len_
                        unprefix_row_end = end
                        unprefix_col_start = token_ranges[p_idx]
                        unprefix_col_end = token_ranges[p_idx] + len_

                        # prefix attention
                        attn_dep += head_attn[
                            prefix_row_start:prefix_row_end,
                            prefix_col_start:prefix_col_end,
                        ].sum()

                        # unprefix attention
                        attn_dep += head_attn[
                            unprefix_row_start:unprefix_row_end,
                            unprefix_col_start:unprefix_col_end,
                        ].sum()

            assert attn_dep > 0
            redundent_attn_ratio = (attn_dep - attn_self) / attn_dep
            one_layer_attention_ratio.append(redundent_attn_ratio)
        attenton_ratio.append(one_layer_attention_ratio)
    return attenton_ratio


def plot(x, Y, path, labels, xlabel, ylabel):

    params = {
        "axes.labelsize": "11",
        "xtick.labelsize": "11",
        "ytick.labelsize": "11",
        "lines.linewidth": 1,
        "legend.fontsize": "11",
        "figure.figsize": "4, 3",
        "legend.loc": "upper center",  # []"upper right", "upper left"]
        "legend.frameon": False,
        "font.family": "Arial",
        "font.serif": "Arial",
    }

    my_params = {
        "ncol": 2,  # 图例列数
        # redundant attention and dependency attention
        # "anchor": (0.43, 1.18),  # 图例位置
        # "columnspacing": 1.,  # 横向图例间距
        # "handletextpad": 0.3,  # 文字距离
        # RedunAttn  DepAttn
        "anchor": (0.5, 1.15),  # 图例位置
        "columnspacing": 2,  # 横向图例间距
        "handletextpad": 0.5,  # 文字距离
        # "anchor": (0.5, 1.2),  # 图例位置
        # "columnspacing": 2,  # 横向图例间距
        # "handletextpad": 0.5,  # 文字距离
        "labelspacing": 0.5,  # 纵向图例间距
        "handleheight": 0.7,  # 图例高度
        "handlelength": 1.2,  # 图例宽度
        "bar_width": 1.1,
        "colors": [
            "C0",
            "C1",
            "C2",
            "C3",
        ],
        "hatchs": ["xx", "..", "**", "++"],
    }

    # xticks = list(range(0, 32))

    plot_stack_bar(
        params,
        my_params,
        Y,
        labels,
        xlabel,
        ylabel,
        # xticks,
        figpath=path,
    )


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


def test(model, tokenizer):

    system = "You are an AI robot, please answer the questions based on the context provided.\n"
    context = [
        "Bob like Amélie type Comedy",
        "Bob like Amélie type Romance",
        "Bob like Amélie director Cameron",
    ]
    query = "Would Bob like tragedy movies?"

    attention, token_ranges, prefix_mask_len = compute_attention(
        model, tokenizer, system, context, query, subgraph_only=True
    )
    attention_ratio = compute_intra_attention_ratio(
        attention, token_ranges, prefix_mask_len
    )

    for l, head_attn_ratio in enumerate(attention_ratio):
        path = f"test_layer_{l}.pdf"
        x = list(range(len(head_attn_ratio)))
        y = head_attn_ratio

        x = np.array(x)
        y1 = np.array(y) * 100
        y2 = 100 - y1
        # print(y1)
        # print(y2)

        Y = np.stack([y1, y2])
        labels = ["Dep. Attention", "Non-Dep. Attention"]
        xlabel = "Head Number"
        ylabel = "Attention Distribution (%)"
        plot(x, Y, path, labels, xlabel, ylabel)


def main():
    args = parse_arguments()
    tokenizer, model, preambel, query = init_tokenizer_model(args.model, args.device)
    args.input_file = "/home/yuanh/rag-cache/depattn/cache/rgb_ent10_pruning30.json"
    data = read_json(args.input_file)

    random.seed(2000)
    data = random.sample(data, 10)

    create_dir("./subgraph")

    all_attention_ratio = []
    all_redundent_attention_ratio = []

    for item in tqdm(data[:], desc="Processing questions"):
        id = item["id"]
        question = item["question"]
        # item["context"] = sorted(item["context"], key=len, reverse=True)
        item["context"] = sorted(item["context"], key=len, reverse=True)
        context = random.sample(item["context"], 3)
        # context = item["context"][:3]
        all_context = []
        for x in context:
            all_context += x
        context = all_context

        query = query.format(question=question)
        attention, token_ranges, prefix_mask_len = compute_attention(
            model, tokenizer, preambel, context, query
        )

        ############################################ dep attntion ratio
        # attention_ratio = compute_intra_attention_ratio(
        #     attention, token_ranges, prefix_mask_len
        # )
        # all_attention_ratio.append(np.array(attention_ratio))
        ############################################

        ############################################ redundent attention
        redundent_attention_ratio = compute_redudent_attention_ratio(
            attention, token_ranges, prefix_mask_len
        )
        all_redundent_attention_ratio.append(np.array(redundent_attention_ratio))
        ############################################

        ########################################################################
        # for l, head_attn_ratio in enumerate(attention_ratio):
        #     path = f'./subgraph/Q_{id}_layer_{l}.pdf'
        #     x = np.arange(len(head_attn_ratio))
        #     y1 = np.array(head_attn_ratio) * 100
        #     y2 = 100 - y1
        #     # print(y1)
        #     # print(y2)

        #     Y = np.stack([y1, y2])
        #     labels = ["Dep. Attention", "Non-Dep. Attention"]
        #     xlabel = "Head Number"
        #     ylabel = "Attention Distribution (%)"
        #     plot(x, Y, path, labels, xlabel, ylabel)

        # layer_attention_ratio = np.array(attention_ratio).mean(axis=1)

        # Y = np.stack([layer_attention_ratio, 100- layer_attention_ratio])
        # labels = ["Dep. Attention", "Non-Dep. Attention"]
        # xlabel = "Layer Number"
        # ylabel = "Attention Distribution (%)"

        # plot(x, Y, f'./subgraph/Q_{id}.pdf', labels, xlabel, ylabel)
        # print(np.array(attention_ratio).shape, layer_attention_ratio.shape)
        ########################################################################

    ############################################ dep attntion ratio
    # head attn of all data sample
    # all_attention_ratio = np.array(all_attention_ratio)
    # print(f"{all_attention_ratio.shape=}")
    # all_attention_ratio = all_attention_ratio.mean(axis=0)

    # print("(layer, head)")
    # print(all_attention_ratio)

    # for l, head_attn_ratio in enumerate(all_attention_ratio):
    #     path = f"./subgraph/Q_layer_{l}.pdf"
    #     x = np.arange(len(head_attn_ratio))
    #     y1 = np.array(head_attn_ratio) * 100
    #     y2 = 100 - y1
    #     Y = np.stack([y1, y2])
    #     labels = ["Dep. Attention", "Non-Dep. Attention"]
    #     xlabel = "Head Number"
    #     ylabel = "Attention Distribution (%)"
    #     plot(x, Y, path, labels, xlabel, ylabel)

    # # layer attn of all data sample
    # layer_attention_ratio = all_attention_ratio.mean(axis=1) * 100

    # print("(layer)")
    # print(layer_attention_ratio)

    # Y = np.stack([layer_attention_ratio, 100 - layer_attention_ratio])
    # labels = ["Dep. Attention", "Non-Dep. Attention"]
    # xlabel = "Layer Number"
    # ylabel = "Attention Distribution (%)"

    # plot(x, Y, f"./subgraph/Q.pdf", labels, xlabel, ylabel)

    # for adjust figure parameters
    # all_redundent_attention_ratio = [[40] * 32] * 32

    ############################################ redundent attention
    # head attn of all data sample
    all_redundent_attention_ratio = np.array(all_redundent_attention_ratio)
    print(f"{all_redundent_attention_ratio.shape=}")
    all_redundent_attention_ratio = all_redundent_attention_ratio.mean(axis=0)

    print("redundent (layer, head)")
    print(all_redundent_attention_ratio)

    for l, head_attn_ratio in enumerate(all_redundent_attention_ratio):
        path = f"./subgraph/Q_layer_{l}_redundent.pdf"
        x = np.arange(len(head_attn_ratio))
        y1 = np.array(head_attn_ratio) * 100
        y2 = 100 - y1
        Y = np.stack([y1, y2])
        # labels = ["Inter-Path (Redundent)", "Intra-Path"]
        # labels = ["Redundent Attention", "Dependency Attention"]
        # labels = ["Redundent Attention", "Dependency Attention"]
        labels = ["RedunAttn", "DepAttn"]
        xlabel = "Head Number"
        ylabel = "Attention Distribution (%)"
        plot(x, Y, path, labels, xlabel, ylabel)

    # layer attn of all data sample
    layer_attention_ratio = all_redundent_attention_ratio.mean(axis=1) * 100

    print("redundent (layer)")
    print(layer_attention_ratio)

    Y = np.stack([layer_attention_ratio, 100 - layer_attention_ratio])
    # labels = ["Inter-Path (Redundent)", "Intra-Path"]
    # labels = ["Redundent Attention", "Dependency Attention"]
    labels = ["RedunAttn", "DepAttn"]
    xlabel = "Layer Number"
    ylabel = "Attention Distribution (%)"

    plot(x, Y, f"./subgraph/Q_redundent.pdf", labels, xlabel, ylabel)


if __name__ == "__main__":
    main()
