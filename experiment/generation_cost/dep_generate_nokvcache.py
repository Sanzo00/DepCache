# import json
import argparse

import torch
# from torch.nn import functional as F
import numpy as np
from Block_Attention.src.data.dep import get_dataset as get_dataset_dep
from utils import read_json  # noqa
from tqdm import tqdm
# from tqdm import tqdm
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union  # noqa

from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, LlamaConfig, LlamaForCausalLM
from llama_index.core.utils import print_text
from utils import get_accuracy, checkanswer

from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    AutoModelForCausalLM,
    #   PreTrainedModel,
    GenerationConfig,
    set_seed,
    AutoConfig)


def pkv_to_device(pkv: DynamicCache, device: Union[torch.device,
                                                   str]) -> DynamicCache:
    for i in range(0, len(pkv.key_cache)):
        pkv.key_cache[i] = pkv.key_cache[i].to(device=device)
        pkv.value_cache[i] = pkv.value_cache[i].to(device=device)
    return pkv


def rotate_half(x):
    """
    transformers.models.llama.modeling_llama.rotate_half
    Rotates half the hidden dims of the input.
    """
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat(tensors=(-x2, x1), dim=-1)


def apply_rotary_pos_emb(k, cos, sin, position_ids, unsqueeze_dim=1):
    """
    transformers.models.llama.modeling_llama.apply_rotary_pos_emb
    Applies Rotary Position Embedding to the query and key tensors.

    Args:
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    # q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return k_embed.to(dtype=torch.bfloat16)


def apply_pkv_rotary_position_embeddings(
        pkv: DynamicCache, emb: LlamaRotaryEmbedding) -> DynamicCache:
    device = pkv.key_cache[0].device
    emb.to(device=device)
    position_ids = torch.arange(start=0,
                                end=pkv.key_cache[0].size(-2),
                                dtype=torch.int64,
                                device=device)
    position_ids = position_ids.unsqueeze(dim=0).repeat(
        repeats=[pkv.key_cache[0].size(0), 1])
    cos, sin = emb(x=pkv.key_cache[0].to(dtype=torch.float32),
                   position_ids=position_ids)
    for i in range(0, len(pkv.key_cache)):
        pkv.key_cache[i] = apply_rotary_pos_emb(
            k=pkv.key_cache[i].to(dtype=torch.float32),
            cos=cos,
            sin=sin,
            position_ids=position_ids)
    return pkv


def apply_pkv_rerotary_position_embeddings(
        pkv: DynamicCache, emb: LlamaRotaryEmbedding) -> DynamicCache:
    device = pkv.key_cache[0].device
    emb.to(device=device)
    position_ids = torch.arange(start=0,
                                end=pkv.key_cache[0].size(-2),
                                dtype=torch.int64,
                                device=device)
    position_ids = position_ids.unsqueeze(dim=0).repeat(
        repeats=[pkv.key_cache[0].size(0), 1])
    cos, sin = emb(x=pkv.key_cache[0].to(dtype=torch.float32),
                   position_ids=position_ids)
    for i in range(0, len(pkv.key_cache)):
        pkv.key_cache[i] = apply_rotary_pos_emb(
            k=pkv.key_cache[i].to(dtype=torch.float32),
            cos=cos,
            sin=-sin,
            position_ids=position_ids)
    return pkv


def merge_and_rotary_past_key_values(
        pkvs: List[DynamicCache], emb: LlamaRotaryEmbedding) -> DynamicCache:
    cache = pkvs[0]
    for l_idx in range(0, len(cache)):
        cache.key_cache[l_idx] = torch.cat(
            tensors=[cache.key_cache[l_idx]] +
            [pkvs[b_idx].key_cache[l_idx] for b_idx in range(1, len(pkvs))],
            dim=-2)
        cache.value_cache[l_idx] = torch.cat(
            tensors=[cache.value_cache[l_idx]] +
            [pkvs[b_idx].value_cache[l_idx] for b_idx in range(1, len(pkvs))],
            dim=-2)
    cache = apply_pkv_rotary_position_embeddings(pkv=cache, emb=emb)
    return cache


def generate_attention_mask(attention_mask):
    attention_mask = attention_mask.to(dtype=torch.bfloat16)
    attention_mask = 1.0 - attention_mask
    attention_mask = attention_mask.masked_fill_(
        mask=attention_mask.to(dtype=torch.bool),
        value=torch.finfo(torch.bfloat16).min)
    return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)


def generate_full_attention(num_tokens):
    attention_mask = torch.tril(torch.ones((num_tokens, num_tokens),
                                           dtype=torch.bool),
                                diagonal=0).cuda()
    return attention_mask


def generate_dep_attention(num_tokens, dep_edge, node_order):
    # 根据图的结构计算每个sugraph的下三角矩阵
    # for num_tokens, dep_edge, node_order in zip(num_tokens_list,
    #                                             dep_edges, block_node_orders):
    # 检查graph节点的合法性
    u_nodes = [u for u, _ in dep_edge]
    v_nodes = [v for _, v in dep_edge]
    assert min(u_nodes + v_nodes) == 0 and max(u_nodes +
                                               v_nodes) == num_tokens - 1
    # 初始每个节点拥有与自己attention
    subgraph_mask = torch.eye(num_tokens, dtype=torch.bool)
    # 节点是按照dfs或topo进行排列，这里计算每个节点的下标，用于后面计算attention
    node_pos = {x: i for i, x in enumerate(node_order)}
    # dep_edge是graph的反向闭包
    for i, j in dep_edge:
        # 按照节点下标来将对应位置标记为1
        ii, jj = node_pos[i], node_pos[j]
        subgraph_mask[ii, jj] = 1
    return subgraph_mask.cuda()


def make_dep_attention_for_llama3(
        ins, tokenizer: PreTrainedTokenizer) -> torch.Tensor:
    prompt = ins['prompt']
    print_text(f'{prompt}\n', color='yellow')
    block_input_ids = ins['input_ids']
    block_num_tokens = ins['block_num_tokens']
    block_node_orders = ins['block_node_orders']
    dep_edges = ins['dep_edges']
    assert len(block_num_tokens) >= 4
    # preamble, [graphs], query, generated
    assert len(dep_edges) + 3 == len(block_num_tokens)
    block_input_ids = torch.tensor(data=block_input_ids, dtype=torch.int64)
    total_tokens = block_input_ids.size(-1)
    assert total_tokens == sum(block_num_tokens)

    block_masks = []
    preamble_num_tokens = block_num_tokens[0]
    # preamble的下三角矩阵
    block_masks.append(
        torch.tril(torch.ones((preamble_num_tokens, preamble_num_tokens),
                              dtype=torch.bool),
                   diagonal=0))

    # 根据图的结构计算每个sugraph的下三角矩阵
    for num_tokens, dep_edge, node_order in zip(block_num_tokens[1:-2],
                                                dep_edges, block_node_orders):
        # 检查graph节点的合法性
        u_nodes = [u for u, _ in dep_edge]
        v_nodes = [v for _, v in dep_edge]
        assert min(u_nodes + v_nodes) == 0 and max(u_nodes +
                                                   v_nodes) == num_tokens - 1
        # 初始每个节点拥有与自己attention
        subgraph_mask = torch.eye(num_tokens, dtype=torch.bool)
        # 节点是按照dfs或topo进行排列，这里计算每个节点的下标，用于后面计算attention
        node_pos = {x: i for i, x in enumerate(node_order)}
        # dep_edge是graph的反向闭包
        for i, j in dep_edge:
            # 按照节点下标来将对应位置标记为1
            ii, jj = node_pos[i], node_pos[j]
            subgraph_mask[ii, jj] = 1
        block_masks.append(subgraph_mask)

    # (query + generated) mask
    # last_num_tokens = block_num_tokens[-2] + block_num_tokens[-1]

    # query_generated_tokens = block_input_ids[-last_num_tokens:]
    # query_generated_tokens_str = tokenizer.decode(
    #     token_ids=query_generated_tokens)
    # print("query_and_generated:")
    # print_text(f"{query_generated_tokens_str}\n", color='green')

    # block_masks.append(
    #     torch.tril(torch.ones((last_num_tokens, last_num_tokens),
    #                           dtype=torch.bool),
    #                diagonal=0))

    # attention_mask = torch.block_diag(*block_masks)
    # assert attention_mask.size(1) == total_tokens
    # attention_mask[-last_num_tokens:, :total_tokens - last_num_tokens] = 1

    attention_mask = torch.block_diag(*block_masks)
    last_num_tokens = block_num_tokens[-2] + block_num_tokens[-1]
    assert attention_mask.size(1) == total_tokens-last_num_tokens

    attention_mask = attention_mask.to(dtype=torch.bfloat16)
    attention_mask = 1.0 - attention_mask
    attention_mask = attention_mask.masked_fill_(
        mask=attention_mask.to(dtype=torch.bool),
        value=torch.finfo(torch.bfloat16).min)
    return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)


@torch.no_grad()
def build_block_past_key_values(
        item, tokenizer: PreTrainedTokenizer, model: LlamaForCausalLM,
        emb: LlamaRotaryEmbedding) -> Tuple[List[DynamicCache], torch.Tensor]:

    input_ids_list = item['input_ids']
    block_num_tokens = item['block_num_tokens']
    block_node_orders = item['block_node_orders']
    dep_edges = item['dep_edges']

    # preamble, [graphs], query, generated
    assert len(block_num_tokens) >= 4
    assert len(dep_edges) == len(block_num_tokens[1:-2])
    assert len(block_node_orders) == len(block_num_tokens[1:-2])

    # block_input_ids = torch.tensor(data=block_input_ids, dtype=torch.int64)
    # total_tokens = block_input_ids.size(-1)
    total_tokens = len(input_ids_list)
    assert total_tokens == sum(block_num_tokens)
    block_token_offset = [0] + block_num_tokens
    block_token_offset = np.cumsum(block_token_offset).tolist()
    assert total_tokens == block_token_offset[-1]
    # block_token_offset = block_token_offset[:-1] # last block is generate, ignore it
    # block_num_tokens = block_num_tokens[:-1]

    # print(block_token_offset)
    caches: List[DynamicCache] = []
    input_ids = None
    for b_idx, num_block in enumerate(
            block_num_tokens[:-2]):  # ignore query and generate block
        start_idx = block_token_offset[b_idx]
        end_idx = block_token_offset[b_idx + 1]
        assert end_idx - start_idx == num_block
        block_input_ids = torch.tensor(
            data=[input_ids_list[start_idx:end_idx]],
            dtype=torch.int64,
            device=model.device)
        if b_idx == 0:
            input_ids = block_input_ids
        else:
            input_ids = torch.cat(tensors=[input_ids, block_input_ids], dim=-1)

        if b_idx == 0:
            attention_mask_inv = generate_full_attention(num_tokens=num_block)
        else:
            # generate attention mask for subgraph
            dep_edge = dep_edges[b_idx - 1]
            node_order = block_node_orders[b_idx - 1]
            attention_mask_inv = generate_dep_attention(num_tokens=num_block,
                                                        dep_edge=dep_edge,
                                                        node_order=node_order)

        print_text(
            f'block_{b_idx}: {torch.sum(attention_mask_inv).item()} {num_block * (num_block + 1) // 2}\n',
            color='green')
        attention_mask = generate_attention_mask(
            attention_mask=attention_mask_inv)

        # print(attention_mask.device)
        # print(block_input_ids.device)
        output: CausalLMOutputWithPast = model(input_ids=block_input_ids,
                                               attention_mask=attention_mask,
                                               use_cache=True,
                                               past_key_values=DynamicCache(),
                                               return_dict=True)

        past_key_values = output.past_key_values
        # print(type(past_key_values))
        if isinstance(past_key_values, Tuple):
            past_key_values = DynamicCache.from_legacy_cache(past_key_values)

        # print(type(past_key_values))
        # print(type(output))
        # print(type(output.past_key_values))
        # print(len(output.past_key_values))
        # print(len(output.past_key_values[0]))
        # print(type(output.past_key_values[0]))
        # print(type(output.past_key_values[1]))

        pkv = apply_pkv_rerotary_position_embeddings(pkv=past_key_values,
                                                     emb=emb)
        caches.append(pkv)

    b_idx += 1
    assert b_idx == len(block_num_tokens) - 2
    query_start_idx = block_token_offset[b_idx]
    query_end_idx = block_token_offset[b_idx + 1]

    response_input_ids = torch.tensor(
        data=[input_ids_list[query_start_idx:query_end_idx]],
        dtype=torch.int64,
        device=model.device)
    input_ids = torch.cat(tensors=[input_ids, response_input_ids], dim=-1)

    assert input_ids.size(1) == total_tokens - block_num_tokens[-1]
    return caches, input_ids


@torch.no_grad()
def block_generate(item, generation_config: GenerationConfig,
                   model: LlamaForCausalLM, emb: LlamaRotaryEmbedding,
                   tokenizer: PreTrainedTokenizer) -> str:

    input_ids_list = item['input_ids']
    block_num_tokens = item['block_num_tokens']
    generate_num_tokens = block_num_tokens[-1]
    last_num_tokens = block_num_tokens[-2] + block_num_tokens[-1]
    query_start_idx = len(input_ids_list)-last_num_tokens
    query_end_idx = len(input_ids_list)-generate_num_tokens

    input_ids = torch.tensor(
            data=[input_ids_list[:query_start_idx]],
            dtype=torch.int64,
            device=model.device)

    attention_mask = make_dep_attention_for_llama3(
        ins=item, tokenizer=tokenizer)
    attention_mask = attention_mask.to(device=model.device)
    # import time
    # model_time = -time.time()
    output: CausalLMOutputWithPast = model(input_ids=input_ids,
                                           attention_mask=attention_mask,
                                           use_cache=True,
                                           past_key_values=DynamicCache(),
                                           return_dict=True)
    # model_time += time.time()
    # print("model_time:",model_time)
    past_key_values = output.past_key_values
    if isinstance(past_key_values, Tuple):
        past_key_values = DynamicCache.from_legacy_cache(past_key_values)

    input_ids = torch.tensor(
            data=[input_ids_list[:query_end_idx]],
            dtype=torch.int64,
            device=model.device)
    
    input_length = input_ids.size(-1)
    # generate_time = -time.time()
    outputs = model.generate(input_ids=input_ids,
                             generation_config=generation_config,
                             past_key_values=past_key_values,
                             use_cache=True,
                             eos_token_id=[tokenizer.eos_token_id],
                             tokenizer=tokenizer)
    # generate_time += time.time()
    # print("generate_time:",generate_time)

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist()), input_length


@dataclass
class Args:
    model_name: str
    input_file: str
    log_file: str
    device: int


def parse_args() -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--input_file", type=str)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--log_file', type=str, default='')
    args = parser.parse_args()
    if len(args.log_file) == 0:
        from utils.base import get_date_now, create_dir
        model_name = args.model_name.split('/')[-1]
        dataset_name =args.input_file.split('/')[-1]
        create_dir(f'./log/50q/{model_name}')
        args.log_file = f'./log/50q/{model_name}/{dataset_name}_depattn_{get_date_now()}.json'

        print(args.log_file)

    flag = args.model_name.split('/')[-1]
    if flag != 'Qwen2.5-32B-Instruct':
        torch.cuda.set_device(args.device)
    
    return Args(model_name=args.model_name,
                input_file=args.input_file,
                log_file=args.log_file,
                device=args.device)


def load_test_data(test_fp, tokenizer, max_length=102400):
    dataset = get_dataset_dep(fp=test_fp,
                              tokenizer=tokenizer,
                              max_length=max_length,
                              train_prompt=False)
    return dataset.dataset.raw_dataset


def main():
    args = parse_args()
    set_seed(seed=42)
    flag = args.model_name.split('/')[-1]
    if flag == 'Qwen2.5-32B-Instruct':
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa")
    else:
        model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.model_name,
        torch_dtype=torch.bfloat16,
        # device_map="cuda:0",
        # attn_implementation="flash_attention_2",
        attn_implementation="sdpa").cuda()

    config: LlamaConfig = AutoConfig.from_pretrained(
        pretrained_model_name_or_path=args.model_name)
    emb: LlamaRotaryEmbedding = LlamaRotaryEmbedding(
        dim=config.hidden_size // config.num_attention_heads,
        max_position_embeddings=config.max_position_embeddings,
        base=config.rope_theta).to(device=model.device, dtype=torch.float32)
    model.eval()
    emb.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=args.model_name, use_fast=False)

    generation_config = GenerationConfig(do_sample=False,
                                         temperature=1.0,
                                         repetition_penalty=1.0,
                                         num_beams=1,
                                         eos_token_id=tokenizer.eos_token_id,
                                         max_new_tokens=1, #测试TTFT
                                         stop_strings=[
                                             '<|im_end|>', "<|eot_id|>",
                                             "<|end_of_text|>", "<|endoftext|>"
                                         ])

    # dataset = read_json(args.input_file)
    dataset = load_test_data(args.input_file, tokenizer)
    print('dataset', len(dataset))

    all_labels = []
    log_item = []

    for i, item in tqdm(enumerate(dataset), desc="test"):
        # for item in dataset:
        prompt = item['prompt']
        answer = item['answers']
        id = item['id']
        import time
        generate_time = -time.time()
        generated, prompt_length = block_generate(item,
                                   generation_config=generation_config,
                                   model=model,
                                   emb=emb,
                                   tokenizer=tokenizer)
        generate_time += time.time()
        label = checkanswer(generated, answer)
        all_labels.append(label)
        if i % 50 == 0:
            print_text(f"{prompt}\n", color='yellow')
        print_text(f"{generated}\n", color='green')
        print_text(f"answer_{id}: {answer}\n", color='green')
        print_text(f"label_{id}: {label}\n", color='green')
        print_text(f"accuracy_{id}: {get_accuracy(all_labels)}\n",
                   color='green')

        print_text(f"generate_time_{id}: {generate_time}\n",
                   color='green')
        log_item.append({
            'id': id,
            'prompt': prompt,
            'generate': generated,
            'answer': answer,
            'label': label,
            'accuracy': get_accuracy(all_labels),
            'generate_time':generate_time,
            'prompt_length':prompt_length,
        })
        from utils import save_to_json
        save_to_json(args.log_file, log_item)

    import numpy as np

    all_generate_time = [item['generate_time'] for item in log_item]
    avg_time = np.average(all_generate_time[3:])


    all_prompt_length = [item['prompt_length'] for item in log_item]
    avg_prompt_length = np.average(all_prompt_length[3:])


    print("average generate time:", avg_time)
    print("average prompt length:", avg_prompt_length)

    log_item.append({
        "avg_generate_time": avg_time,
        "avg_prompt_length": avg_prompt_length,
    })
    from utils import save_to_json
    save_to_json(args.log_file, log_item)
    
    accuracy = get_accuracy(all_labels)
    print("overall accuracy", accuracy)


if __name__ == '__main__':
    main()
    # from transformers.training_args import TrainingArguments
