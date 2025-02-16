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


def create_attention_visualization(
    attn_matrix,
    token_ranges,
    output_path,
    format="png",
):

    print(token_ranges)

    total_height, total_width = attn_matrix.shape
    print(" total_height ", total_height, "total_width ", total_width)

    mask = np.triu(np.ones_like(attn_matrix), k=1)
    attn_matrix = np.where(mask == 1, 0, attn_matrix)

    intra_attn = 0
    for start, end in zip(token_ranges, token_ranges[1:]):
        intra_attn += attn_matrix[start:end, start:end].sum()
    all_attn = attn_matrix.sum()
    intra_attn_ratio = intra_attn / all_attn

    attn_matrix = np.where(mask == 1, np.nan, attn_matrix)

    plt.figure(figsize=(20, 20))

    norm = Normalize(vmin=0, vmax=0.05)
    # attn_matrix = np.random.uniform(0, 0.05, (5, 5))
    heatmap = plt.imshow(attn_matrix, aspect="auto", norm=norm, cmap="viridis")

    cbar = plt.colorbar(heatmap, fraction=0.046, pad=0.04)
    cbar.set_ticks(np.linspace(0, 0.05, 6))
    cbar.ax.set_title("Attention Value", fontsize=12)

    xticks = np.linspace(0, total_height, num=10, dtype=int)
    yticks = np.linspace(0, total_height, num=10, dtype=int)
    plt.xticks(xticks, labels=[str(int(x)) for x in xticks], rotation=90)
    plt.yticks(yticks, labels=[str(int(y)) for y in yticks])

    plt.xlabel("Key Tokens", fontsize=14)
    plt.ylabel("Query Tokens", fontsize=14)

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

    output_path = f"{output_path}_{intra_attn_ratio:.2f}.{format}"
    plt.savefig(output_path, dpi=100, bbox_inches="tight", pad_inches=0, format=format)
    print("save to", output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s",
    )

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

    parser.add_argument("--block_len", type=int, default=200)

    args = parser.parse_args()

    # data = load_data(args.input_file)

    data = read_json(args.input_file)

    if not os.path.exists("./pdf/random"):
        os.makedirs("./pdf/random")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
    )

    device = args.device
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        attn_implementation="eager",
    ).to(device)

    if "llama" in args.model.lower():
        preamble = llama_preamble
        query = llama_query
    elif "mistral" in args.model.lower():
        preamble = mistral_preamble
        query = mistral_query
    elif "qwen" in args.model.lower():
        preamble = qwen_preamble
        query = qwen_query
    else:
        raise NotImplementedError

    for item in tqdm(data, desc="Processing questions"):
        id = item["id"]
        question = item["question"]
        context = item["context"]

        task = query.format(question=question)
        context_list = ["".join(c) for c in context]
        prompt_block = [preamble] + context_list + [task]

        def encode(tokenizer, x):
            return tokenizer(x, return_tensors="pt").input_ids

        input_ids_list = [encode(tokenizer, block) for block in prompt_block]

        block_length = args.block_len
        norm_input_ids_list = [x[:, :block_length] for x in input_ids_list]

        token_ranges = get_token_ranges(norm_input_ids_list)
        print(token_ranges)

        input_ids = torch.cat(norm_input_ids_list, dim=-1).to(device)
        print(f"{input_ids.shape=}")

        output = model.generate(
            input_ids,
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

        print(f"{attn_matrix.shape=}")
        output_path = f"./pdf/{id}.png"

        create_attention_visualization(
            attn_matrix,
            # sequence_lengths,
            token_ranges,
            output_path,
        )

        torch.cuda.empty_cache()  # Manually release memory from GPU


if __name__ == "__main__":
    main()
