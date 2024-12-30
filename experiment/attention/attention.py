import argparse
import logging
# import sys
# import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
# import json
from matplotlib.colors import Normalize
import os
from depattn.prompt_template import (
    llama_preamble,
    llama_query,
    qwen_preamble,
    qwen_query,
    mistral_preamble,
    mistral_query,
)


def get_token_ranges(tokenizer, prompt_list):

    token_length = [0] + [len(tokenizer(p)['input_ids']) for p in prompt_list]
    prefix_sum = np.cumsum(token_length)

    print(prefix_sum)

    return prefix_sum


def process_attention_matrices(attentions, tokenizer, decoded_text):
    # attention: Tuple of torch.FloatTensor (one for each layer) of shape (batch_size, num_heads, sequence_length, sequence_length)

    print(len(attentions))
    for attn in attentions:
        print(attn[0].shape, attn[1].shape)
    processed_matrices = []
    sequence_lengths = []

    for token_attn in attentions:
        # last layer
        attn_matrix = token_attn[-1]
        print("attention_matrix shape",attn_matrix.shape)
        attn_matrix = attn_matrix.squeeze(0).sum(dim=0)
        print(attn_matrix.shape)

        attn_matrix = attn_matrix.detach().cpu().numpy()

        processed_matrices.append(attn_matrix)
        sequence_lengths.append(attn_matrix.shape[1])

    return processed_matrices, sequence_lengths


def process_attention_matrices_split(attentions, tokenizer, decoded_text):
    # attention: Tuple of torch.FloatTensor (one for each layer) of shape (batch_size, num_heads, sequence_length, sequence_length)

    print(len(attentions))
    for attn in attentions:
        print(attn[0].shape, attn[1].shape)
    processed_matrices = []
    sequence_lengths = []

    for token_attn in attentions:
        # last layer
        attn_matrix = token_attn[-1]
        print("attention_matrix shape",attn_matrix.shape)
        attn_matrix = attn_matrix.squeeze(0)
        print(attn_matrix.shape) #[num_heads,sequence_length, sequence_length]

        attn_matrix = attn_matrix.detach().cpu().numpy()

        processed_matrices.append(attn_matrix)
        sequence_lengths.append(attn_matrix.shape[2])

  

    return processed_matrices, sequence_lengths


def create_attention_visualization_split(processed_matrices, sequence_lengths,
                                   tokenizer, prompt, decoded_text,
                                   token_ranges, output_path, documents):
    total_height = processed_matrices[0].shape[1] + len(processed_matrices) - 1
    total_width = sequence_lengths[-1]
    head_num = processed_matrices[0].shape[0]#获取第一个维度head_num
    print("head_num",head_num)

    print(" total_height ",total_height, "total_width ",total_width)
    #前面再加一个维度
    combined_attention = np.zeros((head_num, total_height, total_width))


    
    
    for m in processed_matrices:
        print("m shape",m.shape)


    for h in range(head_num):
        current_row = 0
        for idx, matrix in enumerate(processed_matrices):
            rows, cols = matrix[h].shape
            print("rows",rows,"cols",cols)
            combined_attention[h][current_row:current_row + rows, :cols] = matrix[h]
            current_row += rows




    mask = np.triu(np.ones_like(combined_attention), k=1)
    combined_attention = np.where(mask == 1, np.nan, combined_attention)

    resolution_multiplier = 4
    # high_res_attention = np.repeat(np.repeat(combined_attention,
    #                                          resolution_multiplier,
    #                                          axis=0),
    #                                resolution_multiplier,
    #                                axis=1)

    high_res_attention = combined_attention

    # high_res_height, high_res_width = high_res_attention.shape

    print(combined_attention.shape)
    print(high_res_attention.shape)

    fig, axes = plt.subplots(nrows=8, ncols=4, figsize=(20, 20), dpi=300)
    axes = axes.flatten()  # Flatten the axes for easier iteration

    # Normalize values for color scale
    norm = Normalize(vmin=0, vmax=0.005)

    os.makedirs(output_path, exist_ok=True)

    # 对每个头进行迭代，生成并保存对应的图片
    head_num = processed_matrices[0].shape[0]  # 获取头的数量
    for h in range(head_num):
        plt.figure(figsize=(20, 20), dpi=300)

        # 获取每个头的注意力矩阵
        head_attention = high_res_attention[h]

        norm = Normalize(vmin=0, vmax=0.005)  # 正常化
        heatmap = plt.imshow(head_attention, aspect='auto', norm=norm, cmap='viridis')

        cbar = plt.colorbar(heatmap, fraction=0.046, pad=0.04)
        cbar.set_ticks(np.linspace(0, 0.005, 6))
        cbar.ax.set_title("Attention Value", fontsize=12)

        xticks = np.linspace(0, total_height - 1, num=min(total_width, 50), dtype=int)
        yticks = np.linspace(0, total_height - 1, num=min(total_height, 50), dtype=int)
        plt.xticks(xticks, labels=[str(int(x)) for x in xticks], rotation=90)
        plt.yticks(yticks, labels=[str(int(y)) for y in yticks])

        plt.xlabel("Key Tokens", fontsize=14)
        plt.ylabel("Query Tokens", fontsize=14)

        # 添加 token_ranges 范围的矩形框
        for i in range(len(token_ranges) - 1):
            start, end = token_ranges[i], token_ranges[i + 1]
            rect = Rectangle((start, start), end - start, end - start,
                             fill=False, color='red', linewidth=3)
            plt.gca().add_patch(rect)

        plt.tight_layout()

        # 为每个头生成并保存图片
        head_image_path = os.path.join(output_path, f'head{h+1}.png')
        plt.savefig(head_image_path, dpi=300, bbox_inches='tight')
        print(f"Saved head {h+1} attention image to {head_image_path}")
        plt.close()


def create_attention_visualization(processed_matrices, sequence_lengths,
                                   tokenizer, prompt, decoded_text,
                                   token_ranges, output_path, documents):
    total_height = processed_matrices[0].shape[0] + len(processed_matrices) - 1
    total_width = sequence_lengths[-1]

    print(" total_height ",total_height, "total_width ",total_width)
    combined_attention = np.zeros((total_height, total_width))
    current_row = 0
    for idx, matrix in enumerate(processed_matrices):
        rows, cols = matrix.shape
        combined_attention[current_row:current_row + rows, :cols] = matrix
        current_row += rows

    mask = np.triu(np.ones_like(combined_attention), k=1)
    combined_attention = np.where(mask == 1, np.nan, combined_attention)

    resolution_multiplier = 4
    # high_res_attention = np.repeat(np.repeat(combined_attention,
    #                                          resolution_multiplier,
    #                                          axis=0),
    #                                resolution_multiplier,
    #                                axis=1)
    # print(f"high_res_attention shape{high_res_attention.shape}")

    high_res_attention = combined_attention

    high_res_height, high_res_width = high_res_attention.shape

    print("combined_attention",combined_attention.shape)
    print("high_res_attention",high_res_attention.shape)

    plt.figure(figsize=(20, 20), dpi=300)

    norm = Normalize(vmin=0, vmax=0.05)
    heatmap = plt.imshow(high_res_attention,
                         aspect='auto',
                         norm=norm,
                         cmap='viridis')

    cbar = plt.colorbar(heatmap, fraction=0.046, pad=0.04)
    cbar.set_ticks(np.linspace(0, 0.05, 6))
    cbar.ax.set_title("Attention Value", fontsize=12)

    xticks = np.linspace(0,
                         total_height - 1,
                         num=min(total_width, 50),
                         dtype=int)
    yticks = np.linspace(0,
                         total_height - 1,
                         num=min(total_height, 50),
                         dtype=int)
    plt.xticks(xticks, labels=[str(int(x)) for x in xticks], rotation=90)
    plt.yticks(yticks, labels=[str(int(y)) for y in yticks])

    plt.xlabel("Key Tokens", fontsize=14)
    plt.ylabel("Query Tokens", fontsize=14)

    for i in range(len(token_ranges) - 1):
        start, end = token_ranges[i], token_ranges[i + 1]
        rect = Rectangle((start, start),
                         end - start,
                         end - start,
                         fill=False,
                         color='red',
                         linewidth=3)
        plt.gca().add_patch(rect)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print("save to", output_path)
    plt.close()


def generate_and_visualize(prompt,
                           model,
                           tokenizer,
                           token_ranges,
                           output_path,
                           documents,
                           max_length=7000):
    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
    output = model.generate(inputs.input_ids,
                            max_length=max_length,
                            output_attentions=True,
                            do_sample=False,
                            output_hidden_states=True,
                            return_dict_in_generate=True)

    sequences = output.sequences
    attentions = output.attentions
    decoded_text = tokenizer.batch_decode(
        sequences,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False)[0]

    processed_matrices, sequence_lengths = process_attention_matrices(
        attentions, tokenizer, decoded_text)
    print(type(processed_matrices))

    create_attention_visualization(processed_matrices, sequence_lengths,
                                   tokenizer, prompt, decoded_text,
                                   token_ranges, output_path, documents)

    return attentions, decoded_text


#返回两个列表，一个是每个sub_list的共同前缀长度，一个是每个元素的具体长度[[5,6,6]...]
def get_common_prefix(tokenizer, context):
    """
    对每个子列表计算共同前缀长度和每个元素的具体长度。

    参数：
    - tokenizer: 一个具有 'encode' 方法的标记器对象，用于将字符串标记化为标记列表。
    - context (list of lists): 一个包含多个子列表的列表，每个子列表包含多个字符串。

    返回：
    - tuple:
        - common_prefix_lengths (list): 每个子列表的共同前缀长度。
        - element_lengths (list of lists): 每个子列表中每个元素的具体长度。
    """
    common_prefix_lengths = []
    element_lengths = []
    
    for idx, sub_list in enumerate(context):
        if not sub_list:
            # 如果子列表为空，添加0和空列表
            common_prefix_lengths.append(0)
            element_lengths.append([])
            continue
        
        # 尝试标记化每个元素
        try:
            # 使用 tokenizer.encode 将字符串转换为标记ID列表
            tokenized_sublist = [tokenizer.encode(item, add_special_tokens=False) for item in sub_list]
            # print("tokenized_sublist",tokenized_sublist)
        except Exception as e:
            print(f"错误: 在项目索引 {idx} 的子列表中进行标记化时出错 - {e}")
            common_prefix_lengths.append(0)
            element_lengths.append([0] * len(sub_list))
            continue
        
        # 计算每个元素的长度
        lengths = [len(tokens) for tokens in tokenized_sublist]
        element_lengths.append(lengths)
        
        # 找到最短的标记长度
        min_len = min(lengths)
        
        # 计算共同前缀长度
        common_len = 0
        for i in range(min_len):
            # 获取第一个元素在第i个位置的标记
            current_token = tokenized_sublist[0][i]
            # 检查所有元素在第i个位置的标记是否相同
            if all(tokens[i] == current_token for tokens in tokenized_sublist):
                common_len += 1
            else:
                break
        common_prefix_lengths.append(common_len)
    
    return common_prefix_lengths, element_lengths

# create_attention_visualization(processed_matrices, sequence_lengths,
#                                tokenizer, prompt, response,
#                                token_ranges, output_path, context)

# def create_dep_attention_visualization(common_prefix_lengths, element_lengths,tokenizer,model,output_path, context):
#     for i in range(len(context)):




def main():
    parser = argparse.ArgumentParser()
    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--input_file",
                        type=str,
                        default="rgb_ent80_pruning30.json",
                        help="Input JSON file path")

    parser.add_argument("--model",
                        type=str,
                        default="/home/hdd/model/Meta-Llama-3-8B-Instruct")

    args = parser.parse_args()

    # data = load_data(args.input_file)
    from utils import read_json
    data = read_json(args.input_file)

    if not os.path.exists('pdf'):
        os.makedirs('pdf')

    tokenizer = AutoTokenizer.from_pretrained(args.model, )
    model = AutoModelForCausalLM.from_pretrained(args.model,
                                                 torch_dtype=torch.float16,
                                                 device_map="auto",
                                                 attn_implementation="eager",
                                                 max_memory={
                                                     0: "20GB",
                                                     1: "20GB",
                                                     2: "20GB",
                                                     3: "20GB"
                                                 })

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

    i = 0
    for item in tqdm(data, desc="Processing questions"):
        # dict_keys(['id', 'context', 'context_str', 'question', 'answer'])
        # id = item['id']
        question = item['question']
        context = item['context']
        context_str = item['context_str']
        # answer = item['answer']

        task = query.format(question=question)

        prompt = preamble + context_str + task

        inputs = tokenizer(prompt, return_tensors="pt").to("cpu")

        input_length = inputs.input_ids.shape[1]
        print("input length:",input_length)
        max_length = input_length + 10
        output = model.generate(inputs.input_ids,
                                max_length=max_length,
                                output_attentions=True,
                                do_sample=False,
                                output_hidden_states=True,
                                return_dict_in_generate=True)

        sequences = output.sequences
        attentions = output.attentions
        # hidden_states = output.hidden_states
        # past_key_values = output.past_key_values

        response = tokenizer.batch_decode(
            sequences[:, input_length:],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False)[0]

        context_list = [''.join(c) for c in context]
        token_ranges = get_token_ranges(tokenizer, [preamble] + context_list +
                                        [task + response])
        print("token range:",token_ranges)

        processed_matrices, sequence_lengths = process_attention_matrices(
            attentions, tokenizer, response)

        output_path = f'./pdf/random/{i}'

        create_attention_visualization(processed_matrices, sequence_lengths,
                                       tokenizer, prompt, response,
                                       token_ranges, output_path, context)
        
        i = i+1

        if i > 5:
            exit(0)





#以复用token为粒度的主函数
def dep_main():
    parser = argparse.ArgumentParser()
    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--input_file",
                        type=str,
                        default="rgb_ent4_pruning3.json",
                        help="Input JSON file path")

    parser.add_argument("--model",
                        type=str,
                        default="/home/hdd/model/Meta-Llama-3-8B-Instruct")

    args = parser.parse_args()

    # data = load_data(args.input_file)
    from utils import read_json
    data = read_json(args.input_file)

    if not os.path.exists('pdf'):
        os.makedirs('pdf')

    tokenizer = AutoTokenizer.from_pretrained(args.model, )
    model = AutoModelForCausalLM.from_pretrained(args.model,
                                                 torch_dtype=torch.float16,
                                                 device_map="auto",
                                                 attn_implementation="eager",
                                                 max_memory={
                                                     0: "20GB",
                                                     1: "20GB",
                                                     2: "20GB",
                                                     3: "20GB"
                                                 })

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

    i = 0
    for item in tqdm(data, desc="Processing questions"):
        # dict_keys(['id', 'context', 'context_str', 'question', 'answer'])
        # id = item['id']
        sub_context = []
        question = item['question']
        context = item['context']
        common_prefix_lengths, element_lengths = get_common_prefix(tokenizer, context)

        print("共同前缀长度:", common_prefix_lengths)
        print("每个元素的具体长度:", element_lengths)

        exit(0)



if __name__ == "__main__":
   dep_main()