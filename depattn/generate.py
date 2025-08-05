# import json
import argparse

# from tqdm import tqdm
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, TypedDict, Union  # noqa

import torch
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
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

# from torch.nn import functional as F
from depattn.dep import get_dataset as get_dataset_dep
from depattn.dep_prompt import DepPrompt, process_attention_mask
from utils import read_json  # noqa
from utils import checkanswer, checkanswer_rougel, get_accuracy, get_accuracy_rougel
from utils.base import print_text
from utils.prompt import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
)

# from depattn.dep_prompt import Node


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat(tensors=(-x2, x1), dim=-1)


def apply_rotary_pos_emb(k, cos, sin, position_ids, unsqueeze_dim=1):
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
    pkvs: List[DynamicCache],
    emb: LlamaRotaryEmbedding,
    rerotary: bool = True,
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
    if rerotary:
        cache = apply_pkv_rotary_position_embeddings(pkv=cache, emb=emb)
    return cache


@torch.no_grad()
def make_depattn_block(
    item: DepPrompt,
    model: AutoModelForCausalLM,
    emb: Union[LlamaRotaryEmbedding, MistralRotaryEmbedding, Qwen2RotaryEmbedding],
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

        attention_mask = node.compute_attention_mask().cuda()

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


def make_depattn_block_system(
    ins: DepPrompt, model: AutoModelForCausalLM
) -> torch.Tensor:

    query_length = len(ins.query.input_ids)

    input_ids = torch.tensor(
        data=[ins.input_ids], dtype=torch.int64, device=model.device
    )
    input_ids_wo_query = torch.tensor(
        data=[ins.input_ids[:-query_length]], dtype=torch.int64, device=model.device
    )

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
def depattn_generate(
    item: DepPrompt,
    generation_config: GenerationConfig,
    model: LlamaForCausalLM,
    emb: LlamaRotaryEmbedding,
    tokenizer: PreTrainedTokenizer,
    mode: str,
    rerotary: bool = True,
) -> str:

    if mode == "block":
        past_key_values, input_ids = make_depattn_block(item=item, model=model, emb=emb)
        past_key_values = merge_and_rotary_past_key_values(
            pkvs=past_key_values,
            emb=emb,
            rerotary=rerotary,
        )
        input_length = input_ids.size(-1)

    elif mode == "block_system":
        past_key_values, input_ids = make_depattn_block_system(ins=item, model=model)
        input_length = input_ids.size(-1)

    else:
        raise NotImplementedError

    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        past_key_values=past_key_values,
        use_cache=True,
        # eos_token_id=[tokenizer.eos_token_id],
        # eos_token_id=None,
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
    max_tokens: int
    rerotary: int


def parse_args() -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--input_file", type=str)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rerotary", type=int, default=1)
    parser.add_argument("--log_file", type=str, default="")
    parser.add_argument("--mode", type=str, default="block_system")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=20,
    )
    args = parser.parse_args()

    if "dragonball" in args.input_file.lower():
        global checkanswer, get_accuracy
        checkanswer = checkanswer_rougel
        get_accuracy = get_accuracy_rougel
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

        create_dir(f"./log/{model_name_short}")

        args.log_file = f"./log/{model_name_short}/{input_file_short[:-5]}_{args.mode}_{get_date_now()}.json"

        print(args.log_file)

    torch.cuda.set_device(args.device)
    return Args(
        model_name=args.model_name,
        input_file=args.input_file,
        log_file=args.log_file,
        device=args.device,
        mode=args.mode,
        max_tokens=args.max_tokens,
        rerotary=args.rerotary,
    )


def load_test_data(test_fp, tokenizer, max_length=8000):
    dataset = get_dataset_dep(
        fp=test_fp, tokenizer=tokenizer, max_length=max_length, train_prompt=False
    )
    return dataset.dataset.raw_dataset


def load_test_data_prompt(model_name, test_fp, tokenizer, max_length=8000):

    print(test_fp)
    dataset = read_json(test_fp)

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

    prompts = []

    for data in dataset:
        id = data["id"]
        context = data["context"]
        question = data["question"]
        answer = data["answer"]
        # preamble = data["preamble"]
        # query = data["query"]
        # prompt = data["prompt"]

        query_ = query.format(question=question)

        context_str = "\n".join(["\n".join(kg_seqs) for kg_seqs in context])

        prompt = preamble + context_str + query_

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
            tokenizer=tokenizer, system=preamble, context=context, query=query_
        )

        dep_prompt.id = id
        dep_prompt.answer = answer
        dep_prompt.question = question
        dep_prompt.prompt = prompt

        prompts.append(dep_prompt)

        # print(dep_prompt)

    return prompts


def load_llm(model_name):
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",  # 适用于 LLaMA & Mistral, 但 Qwen 可能不同
        # attn_implementation="flash_attention_2",
    ).cuda()

    config = AutoConfig.from_pretrained(pretrained_model_name_or_path=model_name)

    if "llama" in model_name.lower():
        emb = LlamaRotaryEmbedding(config=config).to(
            device=model.device, dtype=torch.float32
        )
    elif "mistral" in model_name.lower():
        emb = MistralRotaryEmbedding(
            dim=config.hidden_size // config.num_attention_heads,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        ).to(device=model.device, dtype=torch.float32)

    elif "qwen" in model_name.lower():
        emb = Qwen2RotaryEmbedding(config=config).to(
            device=model.device, dtype=torch.float32
        )
    else:
        raise ValueError("Unsupported model type: {}".format(model_name))

    model.eval()
    emb.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False
    )

    return model, emb, tokenizer


def main():
    args = parse_args()
    print(args)
    set_seed(seed=42)

    model, emb, tokenizer = load_llm(args.model_name)

    generation_config = GenerationConfig(
        do_sample=False,
        temperature=0,
        repetition_penalty=1.0,
        num_beams=1,
        max_new_tokens=args.max_tokens,
        eos_token_id=tokenizer.eos_token_id,
        stop_strings=[
            "<|im_end|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "</s>",
        ],
        # eos_token_id=999999,
        # stop_strings=None,
    )

    # dataset = read_json(args.input_file)
    # dataset = load_test_data(args.input_file, tokenizer)
    dep_prompts = load_test_data_prompt(args.model_name, args.input_file, tokenizer)

    print("dataset", len(dep_prompts))
    print(dep_prompts[0].answer)

    all_labels = []
    log_item = []

    for i, item in tqdm(enumerate(dep_prompts), desc="test"):
        # for item in dataset:
        prompt = item.prompt
        answer = item.answer
        id = item.id
        generated = depattn_generate(
            item,
            generation_config=generation_config,
            model=model,
            emb=emb,
            tokenizer=tokenizer,
            mode=args.mode,
            rerotary=args.rerotary,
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
                "prompt": prompt if i % 50 == 0 else None,
                "generate": generated,
                "answer": answer,
                "label": label,
                "accuracy": get_accuracy(all_labels),
            }
        )
        from utils import save_to_json

        save_to_json(args.log_file, log_item)

    log_item.append(
        {
            "accuracy": get_accuracy(all_labels),
            "max_tokens": args.max_tokens,
        }
    )
    print_text(f"{log_item[-1]}\n", color="yellow")
    save_to_json(file_path=args.log_file, data=log_item)


if __name__ == "__main__":
    main()
