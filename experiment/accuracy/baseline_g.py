# from llama_index.core.utils import print_text
import argparse

import torch

# from data.rgb_info import get_rgb_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from tqdm import tqdm
from transformers import (  # PreTrainedModel,; set_seed,; AutoConfig
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedTokenizer,
)

# from transformers.cache_utils import DynamicCache
# from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import (  # LlamaRotaryEmbedding, LlamaConfig,
    LlamaForCausalLM,
)

import third_party.sglang.python.sglang as sgl
from third_party.sglang.python.sglang.srt.server_args import ServerArgs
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


def load_llm(model_name, device):
    torch.cuda.set_device(device)
    model: LlamaForCausalLM = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        torch_dtype=torch.bfloat16,
        # device_map=f"cuda:{device}",
        attn_implementation="sdpa",
    ).cuda()
    # attn_implementation="flash_attention_2")
    model.eval()

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False
    )

    return model, tokenizer


def llm_generate(
    prompt, model: LlamaForCausalLM, tokenizer: PreTrainedTokenizer, max_tokens=20
):
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor(data=[input_ids], dtype=torch.int64).cuda()
    input_length = input_ids.size(-1)

    generation_config = GenerationConfig(
        do_sample=False,
        temperature=0,
        repetition_penalty=1.0,
        num_beams=1,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_tokens,
        stop_strings=["<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"],
    )
    outputs = model.generate(
        input_ids=input_ids,
        generation_config=generation_config,
        use_cache=True,
        eos_token_id=[tokenizer.eos_token_id],
        tokenizer=tokenizer,
    )

    return tokenizer.decode(token_ids=outputs[0][input_length:].tolist())


def graphrag(
    graphrag_data,
    log_file,
    model=None,
    tokenizer=None,
    max_tokens=20,
):
    all_labels = []
    data = []
    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        question = item["question"]
        id = item["id"]
        answer = item["answer"]
        preamble = item["preamble"]
        query = item["query"]
        prompt = item["prompt"]

        generate = llm_generate(
            prompt=prompt, model=model, tokenizer=tokenizer, max_tokens=max_tokens
        )

        # answer = [answer]
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        print_text(f"question_{i}: {question}\n", color="blue")
        print_text(f"response_{i}: {generate}\n", color="green")
        print_text(f"answer_{i}: {answer}\n", color="green")
        # print_text(f"label_{i}: {label}\n", color="red")
        print_text(f"accuracy_{i}: {accuracy}\n", color="green")

        data.append(
            {
                "id": id,
                "preamble": preamble,
                "query": query,
                "answer": answer,
                "generate": generate,
                "label": label,
                "prompt": prompt,
                "accuracy": accuracy,
            }
        )
        save_to_json(file_path=log_file, data=data)

    data.append(
        {
            "accuracy": get_accuracy(all_labels),
            "max_tokens": max_tokens,
        }
    )
    print_text(f"{data[-1]}\n", color="yellow")
    save_to_json(file_path=log_file, data=data)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", type=str, default="/home/hdd/model/Meta-Llama-3-8B-Instruct"
    )
    parser.add_argument("--device", type=int, default=0, help="device id")
    parser.add_argument(
        "--input_file",
        type=str,
    )

    parser.add_argument(
        "--log_dir",
        type=str,
        default="",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    print(args)

    model, tokenizer = load_llm(args.model, args.device)

    create_dir(f"./log/{args.log_dir}")

    data_file = args.input_file

    if "dragonball" in data_file.lower():
        checkanswer = checkanswer_rougel
        get_accuracy = get_accuracy_rougel

    file_name = data_file.split("/")[-1]
    log_file = f"./log/{args.log_dir}/{file_name[:-5]}_{get_date_now()}.json"

    assert file_exist(data_file), data_file
    data = read_json(file_path=data_file)

    print(f"load from {data_file}")
    num = min(args.num, len(data)) if args.num > 0 else len(data)
    data = data[: args.num]
    graphrag(
        data[:num],
        log_file,
        model=model,
        tokenizer=tokenizer,
        max_tokens=args.max_tokens,
    )
