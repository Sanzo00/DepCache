# import json
import argparse

# from tqdm import tqdm
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union  # noqa

import torch
from llama_index.core.utils import print_text

# from torch.nn import functional as F
from src.data.dep import get_dataset as get_dataset_dep
from tqdm import tqdm
from transformers import AutoModelForCausalLM  # PreTrainedModel,
from transformers import (
    AutoConfig,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
    set_seed,
)
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (
    LlamaConfig,
    LlamaForCausalLM,
    LlamaRotaryEmbedding,
)

from depattn.dep_prompt import DepPrompt, process_attention_mask
from utils import read_json  # noqa
from utils import checkanswer, get_accuracy

# from depattn.dep_prompt import Node


def rotate_half(x):
    """
    transformers.models.llama.modeling_llama.rotate_half
    Rotates half the hidden dims of the input.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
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
    pkv: DynamicCache, emb: LlamaRotaryEmbedding
) -> DynamicCache:
    device = pkv.key_cache[0].device
    emb.to(device=device)
    position_ids = torch.arange(
        start=0, end=pkv.key_cache[0].size(-2), dtype=torch.int64, device=device
    )
    position_ids = position_ids.unsqueeze(dim=0).repeat(
        repeats=[pkv.key_cache[0].size(0), 1]
    )
    cos, sin = emb(
        x=pkv.key_cache[0].to(dtype=torch.float32), position_ids=position_ids
    )
    for i in range(0, len(pkv.key_cache)):
        pkv.key_cache[i] = apply_rotary_pos_emb(
            k=pkv.key_cache[i].to(dtype=torch.float32),
            cos=cos,
            sin=sin,
            position_ids=position_ids,
        )
    return pkv


def apply_pkv_rerotary_position_embeddings(
    pkv: DynamicCache, emb: LlamaRotaryEmbedding
) -> DynamicCache:
    device = pkv.key_cache[0].device
    emb.to(device=device)
    position_ids = torch.arange(
        start=0, end=pkv.key_cache[0].size(-2), dtype=torch.int64, device=device
    )
    position_ids = position_ids.unsqueeze(dim=0).repeat(
        repeats=[pkv.key_cache[0].size(0), 1]
    )
    cos, sin = emb(
        x=pkv.key_cache[0].to(dtype=torch.float32), position_ids=position_ids
    )
    for i in range(0, len(pkv.key_cache)):
        pkv.key_cache[i] = apply_rotary_pos_emb(
            k=pkv.key_cache[i].to(dtype=torch.float32),
            cos=cos,
            sin=-sin,
            position_ids=position_ids,
        )
    return pkv


def merge_and_rotary_past_key_values(
    pkvs: List[DynamicCache], emb: LlamaRotaryEmbedding
) -> DynamicCache:
    cache = pkvs[0]
    for l_idx in range(0, len(cache)):
        cache.key_cache[l_idx] = torch.cat(
            tensors=[cache.key_cache[l_idx]]
            + [pkvs[b_idx].key_cache[l_idx] for b_idx in range(1, len(pkvs))],
            dim=-2,
        )
        cache.value_cache[l_idx] = torch.cat(
            tensors=[cache.value_cache[l_idx]]
            + [pkvs[b_idx].value_cache[l_idx] for b_idx in range(1, len(pkvs))],
            dim=-2,
        )
    cache = apply_pkv_rotary_position_embeddings(pkv=cache, emb=emb)
    return cache


@torch.no_grad()
def build_block_past_key_values(
    item: DepPrompt,
    tokenizer: PreTrainedTokenizer,
    model: LlamaForCausalLM,
    emb: LlamaRotaryEmbedding,
) -> Tuple[List[DynamicCache], torch.Tensor]:

    caches: List[DynamicCache] = []
    input_ids = None

    for node in item.prompt_order_nodes[:-1]:  # ignore query block
        assert node.input_ids  # is not None
        block_input_ids = torch.tensor(
            data=[node.input_ids], dtype=torch.int64, device=model.device
        )

        if input_ids is None:
            input_ids = block_input_ids
        else:
            input_ids = torch.cat(tensors=[input_ids, block_input_ids], dim=-1)

        attention_mask = node.generate_attention_mask().cuda()

        output: CausalLMOutputWithPast = model(
            input_ids=block_input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            past_key_values=DynamicCache(),
            return_dict=True,
        )

        past_key_values = output.past_key_values
        if isinstance(past_key_values, Tuple):
            past_key_values = DynamicCache.from_legacy_cache(past_key_values)

        pkv = apply_pkv_rerotary_position_embeddings(pkv=past_key_values, emb=emb)
        caches.append(pkv)

    query_input_ids = torch.tensor(
        data=[item.query.input_ids], dtype=torch.int64, device=model.device
    )
    input_ids = torch.cat(tensors=[input_ids, query_input_ids], dim=-1)

    # TODO(sanzo): check input_ids length with dep_prompt
    return caches, input_ids


@torch.no_grad()
def build_block_past_key_values_new(
    item: DepPrompt,
    tokenizer: PreTrainedTokenizer,
    model: LlamaForCausalLM,
    emb: LlamaRotaryEmbedding,
) -> Tuple[List[DynamicCache], torch.Tensor]:

    caches: List[DynamicCache] = []
    input_ids = None

    sys_input_ids = torch.tensor(
        data=[item.system.input_ids], dtype=torch.int64, device=model.device
    )
    sys_attention_mask = item.system.generate_attention_mask().cuda()

    output: CausalLMOutputWithPast = model(
        input_ids=sys_input_ids,
        attention_mask=sys_attention_mask,
        use_cache=True,
        past_key_values=DynamicCache(),
        return_dict=True,
    )

    sys_past_key_values = output.past_key_values
    if isinstance(sys_past_key_values, Tuple):
        sys_past_key_values = DynamicCache.from_legacy_cache(sys_past_key_values)

    pkv = apply_pkv_rerotary_position_embeddings(pkv=sys_past_key_values, emb=emb)
    caches.append(pkv)
    input_ids = sys_input_ids

    # sys_mask_num_rows = sys_attention_mask.shape[-2]
    sys_mask_num_cols = sys_attention_mask.shape[-1]

    for node in item.prompt_order_nodes[1:-1]:  # ignore system and query block
        assert node.input_ids  # is not None
        block_input_ids = torch.tensor(
            data=[node.input_ids], dtype=torch.int64, device=model.device
        )

        if input_ids is None:
            input_ids = block_input_ids
        else:
            input_ids = torch.cat(tensors=[input_ids, block_input_ids], dim=-1)

        # attention_mask = node.generate_attention_mask()

        attention_mask_inv = node.compute_attention_mask().cuda()

        mask_num_rows = attention_mask_inv.shape[-2]
        # mask_num_cols = attention_mask_inv.shape[-1]

        extended_sys_mask_inv = torch.ones(
            (mask_num_rows, sys_mask_num_cols),
            dtype=torch.bool,
            device=sys_attention_mask.device,
        )

        combined_attention_mask_inv = torch.cat(
            (extended_sys_mask_inv, attention_mask_inv), dim=1
        )

        attention_mask = item.generate_attention_mask(
            attention_mask=combined_attention_mask_inv
        ).cuda()

        import copy

        sys_past_key_values_curr = copy.deepcopy(sys_past_key_values)

        output: CausalLMOutputWithPast = model(
            input_ids=block_input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            past_key_values=sys_past_key_values_curr,
            return_dict=True,
        )

        past_key_values = output.past_key_values

        block_length = block_input_ids.size(1)

        current_cache = DynamicCache()
        for key in past_key_values.key_cache:
            current_cache.key_cache.append(key[:, :, -block_length:, :])
        for value in past_key_values.value_cache:
            current_cache.value_cache.append(value[:, :, -block_length:, :])

        if isinstance(current_cache, Tuple):
            current_cache = DynamicCache.from_legacy_cache(current_cache)

        pkv = apply_pkv_rerotary_position_embeddings(pkv=current_cache, emb=emb)
        caches.append(pkv)

    query_input_ids = torch.tensor(
        data=[item.query.input_ids], dtype=torch.int64, device=model.device
    )
    input_ids = torch.cat(tensors=[input_ids, query_input_ids], dim=-1)

    # TODO(sanzo): check input_ids length with dep_prompt
    return caches, input_ids


def make_dep_attention_for_llama3_new(
    ins: DepPrompt, tokenizer: PreTrainedTokenizer, model: LlamaForCausalLM
) -> torch.Tensor:

    query_length = len(ins.query.input_ids)

    input_ids = torch.tensor(
        data=[ins.input_ids], dtype=torch.int64, device=model.device
    )
    input_ids_wo_query = torch.tensor(
        data=[ins.input_ids[:-query_length]], dtype=torch.int64, device=model.device
    )

    # method 1
    # attention_mask_bool = ins.compute_attention_mask_bool().cuda()
    # attention_mask_wo_query = attention_mask_bool[..., :-query_length, :-query_length]
    # attention_mask = process_attention_mask(
    #     attention_mask_wo_query
    # ).cuda()

    # method 2
    attention_mask = ins.compute_attention_mask().cuda()
    attention_mask = attention_mask[..., :-query_length, :-query_length]

    output: CausalLMOutputWithPast = model(
        input_ids=input_ids_wo_query,
        attention_mask=attention_mask,
        use_cache=True,
        past_key_values=DynamicCache(),
        return_dict=True,
    )

    past_key_values = output.past_key_values

    if isinstance(past_key_values, Tuple):
        past_key_values = DynamicCache.from_legacy_cache(past_key_values)

    return past_key_values, input_ids


@torch.no_grad()
def block_generate(
    item: DepPrompt,
    generation_config: GenerationConfig,
    model: LlamaForCausalLM,
    emb: LlamaRotaryEmbedding,
    tokenizer: PreTrainedTokenizer,
    mode: str,
) -> str:

    if mode == "dep_prompt_generate":

        past_key_values, input_ids = build_block_past_key_values(
            item=item, tokenizer=tokenizer, model=model, emb=emb
        )

        # TODO(sanzo): new mask inference is not comparable with dep_generate
        # past_key_values, input_ids = build_block_past_key_values_new(
        #     item=item, tokenizer=tokenizer, model=model, emb=emb)

        past_key_values = merge_and_rotary_past_key_values(
            pkvs=past_key_values, emb=emb
        )
        input_length = input_ids.size(-1)

    elif mode == "dep_prompt_generate_new":

        # past_key_values, input_ids = build_block_past_key_values_new(
        #     item=item, tokenizer=tokenizer, model=model, emb=emb
        # )

        # past_key_values = merge_and_rotary_past_key_values(
        #     pkvs=past_key_values, emb=emb
        # )
        # input_length = input_ids.size(-1)

        past_key_values, input_ids = make_dep_attention_for_llama3_new(
            ins=item, tokenizer=tokenizer, model=model
        )
        input_length = input_ids.size(-1)

        print(past_key_values[0][0].shape)
        print(input_ids.shape)

        # exit(0)

    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        past_key_values=past_key_values,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        tokenizer=tokenizer,
    )

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist())


@dataclass
class Args:
    model_name: str
    input_file: str
    log_file: str
    device: int
    mode: str


def parse_args() -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--input_file", type=str)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--log_file", type=str, default="dragonball_dep.json")
    parser.add_argument("--mode", type=str, default="dep_prompt_generate_new")
    args = parser.parse_args()
    if len(args.log_file) == 0:
        from utils.base import create_dir, get_date_now

        assert args.model_name[-1] != "/"

        if "checkpoint" in args.model_name:
            model_name_short = args.model_name.split("/")[-2]
        else:
            model_name_short = args.model_name.split("/")[-1]
        print(model_name_short)

        assert args.input_file[-1] != "/"
        input_file_short = args.input_file.split("/")[-1]

        create_dir(f"./cache/{model_name_short}")

        args.log_file = (
            f"./cache/{model_name_short}/{input_file_short}_dep_{get_date_now()}"
        )

        print(args.log_file)

    torch.cuda.set_device(args.device)
    return Args(
        model_name=args.model_name,
        input_file=args.input_file,
        log_file=args.log_file,
        device=args.device,
        mode=args.mode,
    )


def load_test_data(test_fp, tokenizer, max_length=8000):
    dataset = get_dataset_dep(
        fp=test_fp, tokenizer=tokenizer, max_length=max_length, train_prompt=False
    )
    return dataset.dataset.raw_dataset


def load_test_data_prompt(test_fp, tokenizer, max_length=8000):

    print(test_fp)
    dataset = read_json(test_fp)

    prompts = []

    for data in dataset:
        id = data["id"]
        context = data["context"]
        question = data["question"]
        answer = data["answer"]
        preamble = data["preamble"]
        query = data["query"]
        prompt = data["prompt"]

        # query_input_ids = tokenizer.encode(query, add_special_tokens=False)
        # sys_input_ids = tokenizer.encode(preamble, add_special_tokens=False)

        # context_input_ids = [[
        #     tokenizer.encode(seq, add_special_tokens=False)
        #     for seq in subgraph
        # ] for subgraph in context]

        # print(type(context))
        # print(type(context[0]))
        # print(type(context[0][0]))
        # exit(0)

        dep_prompt = DepPrompt(
            tokenizer=tokenizer, system=preamble, context=context, query=query
        )

        dep_prompt.id = id
        dep_prompt.answer = answer
        dep_prompt.question = question
        dep_prompt.prompt = prompt

        prompts.append(dep_prompt)

        # print(dep_prompt)

    return prompts


def main():
    args = parse_args()
    set_seed(seed=42)

    model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.model_name,
        torch_dtype=torch.bfloat16,
        # device_map="cuda:0",
        # attn_implementation="flash_attention_2",
        attn_implementation="sdpa",
    ).cuda()
    config: LlamaConfig = AutoConfig.from_pretrained(
        pretrained_model_name_or_path=args.model_name
    )
    emb: LlamaRotaryEmbedding = LlamaRotaryEmbedding(
        dim=config.hidden_size // config.num_attention_heads,
        max_position_embeddings=config.max_position_embeddings,
        base=config.rope_theta,
    ).to(device=model.device, dtype=torch.float32)
    model.eval()
    emb.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=args.model_name, use_fast=False
    )

    generation_config = GenerationConfig(
        do_sample=False,
        temperature=0,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=20,
        stop_strings=[
            "<|im_end|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "</s>",
        ],
    )

    # dataset = read_json(args.input_file)
    # dataset = load_test_data(args.input_file, tokenizer)
    dep_prompts = load_test_data_prompt(args.input_file, tokenizer)

    print("dataset", len(dep_prompts))
    print(dep_prompts[0].answer)

    all_labels = []
    log_item = []

    for i, item in tqdm(enumerate(dep_prompts), desc="test"):
        # for item in dataset:
        prompt = item.prompt
        answer = item.answer
        id = item.id
        generated = block_generate(
            item,
            generation_config=generation_config,
            model=model,
            emb=emb,
            tokenizer=tokenizer,
            mode=args.mode,
        )

        label = checkanswer(generated, answer)
        all_labels.append(label)
        if i % 50 == 0:
            print_text(f"{prompt}\n", color="yellow")
        print_text(f"{generated}\n", color="blue")
        print_text(f"answer_{id}: {answer}\n", color="green")
        print_text(f"label_{id}: {label}\n", color="green")
        print_text(f"accuracy_{id}: {get_accuracy(all_labels)}\n", color="yellow")

        log_item.append(
            {
                "id": id,
                "prompt": prompt,
                "generate": generated,
                "answer": answer,
                "label": label,
                "accuracy": get_accuracy(all_labels),
            }
        )
        from utils import save_to_json

        save_to_json(args.log_file, log_item)

    accuracy = get_accuracy(all_labels)
    print("overall accuracy", accuracy)


if __name__ == "__main__":
    main()
