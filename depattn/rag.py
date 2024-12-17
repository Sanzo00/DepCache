# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
# from sklearn.model_selection import train_test_split

# from transformers.cache_utils import DynamicCache
# from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (
    # LlamaRotaryEmbedding, LlamaConfig,
    LlamaForCausalLM)
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    AutoModelForCausalLM,
    #   PreTrainedModel,
    GenerationConfig,
    # set_seed,
    # AutoConfig
)

import torch


def load_llm(model_name):
    model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        # device_map=f"cuda:{device}",
        attn_implementation="sdpa").cuda()
    # attn_implementation="flash_attention_2")
    model.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False)

    return model, tokenizer


def llm_generate(prompt, model: LlamaForCausalLM,
                 tokenizer: PreTrainedTokenizer):
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor(data=[input_ids], dtype=torch.int64).cuda()
    input_length = input_ids.size(-1)

    generation_config = GenerationConfig(do_sample=False,
                                         temperature=1.0,
                                         repetition_penalty=1.0,
                                         num_beams=1,
                                         eos_token_id=tokenizer.eos_token_id,
                                         max_new_tokens=200,
                                         stop_strings=[
                                             '<|im_end|>', "<|eot_id|>",
                                             "<|end_of_text|>", "<|endoftext|>"
                                         ])
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        # tokenizer=tokenizer
    )

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist())


def graphrag(data, log_file, model=None, tokenizer=None):

    all_labels = []
    for item in data:
        prompt = item['prompt']
        answer = item['answer']
        i = item['id']

        generate = llm_generate(prompt=prompt,
                                model=model,
                                tokenizer=tokenizer)

        from utils import get_accuracy, checkanswer
        label = checkanswer(generate, answer)
        all_labels.append(label)

        print_text(f'{prompt}\n', color='yellow')
        print_text(f'{generate}\n', color='green')
        print_text(f'answer_{i}: {answer}\n', color='blue')
        print_text(f'label_{i}: {label}\n', color='blue')

        item['generated'] = generate
        item['label'] = label

    accuracy = get_accuracy(all_labels)
    print_text(f"accuracy: {accuracy}\n")
    save_to_json(file_path=log_file, data=data)
    return data


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--model",
                        type=str,
                        default="/home/hdd/model/Meta-Llama-3-8B")
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument("--dataset", type=str, default="rgb")
    # parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=10,
                        help='number of triples retrieved for each entity')
    args = parser.parse_args()

    print(args)
    torch.cuda.set_device(args.device)

    model, tokenizer = load_llm(args.model)
    model_name = args.model.split('/')[-1]

    from utils import file_exist, read_json, save_to_json
    data_file = f'./cache/{args.dataset}/{args.dataset}_ent{args.ent}_limit{args.limit}.json'
    assert file_exist(data_file)
    data = read_json(file_path=data_file)
    print(f"load from {data_file}")

    log_file = f'./cache/{args.dataset}/{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}.json'

    data = graphrag(data, log_file, model=model, tokenizer=tokenizer)
