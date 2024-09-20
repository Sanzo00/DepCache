from vllm import LLM, SamplingParams
import os
# import logging
from transformers import AutoTokenizer

from llama_index.core.utils import print_text
import time
import random
import argparse
import numpy as np
# import numpy as np
# logger = logging.getLogger(__name__)
# logger.setLevel(logging.WARN)
# Initialize the tokenizer
# model_name = "bert-base-uncased"
# model_name = '/home/hdd/model/llama2-7b-hf'

tokenizer = None

kg_seq_list = [
    'Taylor <-Interview with her- King',
    'Taylor <-Interview with her- James',
    'Taylor <-Interview with her- cat',
    'Taylor <-Interview with her- Dog',
    "Taylor <-Interview with her- Lion",
    "Taylor <-Interview with her- Tiger",
    "Taylor <-Interview with her- Elephant",
    "Taylor <-Interview with her- Giraffe",
    "Taylor <-Interview with her- Hippopotamus",
    "Taylor <-Interview with her- Zebra",
    "Taylor <-Interview with her- Kangaroo",
    "Taylor <-Interview with her- Panda",
    "Taylor <-Interview with her- Dolphin",
    "Taylor <-Interview with her- Penguin",
    "Taylor <-Has title of- Lion",
    "Taylor <-Has title of- Tiger",
    "Taylor <-Has title of- Elephant",
    "Taylor <-Has title of- Giraffe",
    "Taylor <-Has title of- Hippopotamus",
    "Taylor <-Has title of- Zebra",
    "Taylor <-Has title of- Kangaroo",
    "Taylor <-Has title of- Panda",
    "Taylor <-Has title of- Dolphin",
    "Taylor <-Has title of- Penguin",
    'Sanzo <-Interview with her- King',
    'Sanzo <-Interview with her- James',
    'Sanzo <-Interview with her- cat',
    'Sanzo <-Interview with her- Dog',
    "Sanzo <-Interview with her- Lion",
    "Sanzo <-Interview with her- Tiger",
    "Sanzo <-Interview with her- Elephant",
    "Sanzo <-Interview with her- Giraffe",
    "Sanzo <-Interview with her- Hippopotamus",
    "Sanzo <-Interview with her- Zebra",
    "Sanzo <-Interview with her- Kangaroo",
    "Sanzo <-Interview with her- Panda",
    "Sanzo <-Interview with her- Dolphin",
    "Sanzo <-Interview with her- Penguin",
    "Sanzo <-Has title of- Lion",
    "Sanzo <-Has title of- Tiger",
    "Sanzo <-Has title of- Elephant",
    "Sanzo <-Has title of- Giraffe",
    "Sanzo <-Has title of- Hippopotamus",
    "Sanzo <-Has title of- Zebra",
    "Sanzo <-Has title of- Kangaroo",
    "Sanzo <-Has title of- Panda",
    "Sanzo <-Has title of- Dolphin",
    "Sanzo <-Has title of- Penguin",
]

system_prompt = "You are an expert Q&A system that is trusted around the world. Always answer queries using the contextual information provided rather than prior knowledge. Answer questions based on knowledge sequences.\n"


def encode(text):
    return tokenizer.encode(text, add_special_tokens=True)


def decode(text):
    return tokenizer.decode(text)


def find_subsequence(main_list, sub_list):
    sub_len = len(sub_list)
    for i in range(len(main_list) - sub_len + 1):
        if main_list[i:i + sub_len] == sub_list:
            return i
    return -1


def get_kg_sequences(prompt,
                     kg_start_str='Your are QA expert.\n',
                     kg_end_str=' Please answer',
                     verbose=False):

    # get kg prompt
    start = prompt.find(kg_start_str) + len(kg_start_str)
    end = prompt.find(kg_end_str)
    kg_prompt = prompt[start:end].strip()

    if verbose:
        print('kg_prompt:', repr(kg_prompt))

    kg_seqs = [
        seq.strip() + ',' for seq in kg_prompt.split(',') if len(seq) > 0
    ]

    if verbose:
        print(kg_seqs)

    return kg_seqs


def get_reuse_token_range(prompt, reuse_seqs, verbose=False):

    prompt_token = encode(prompt)
    reuse_seq_tokens = [encode(seq) for seq in reuse_seqs]

    if verbose:
        print('prompt_token', prompt_token)
        print('reuse_seq_tokens', reuse_seq_tokens)

    reuse_seq_token_offset = []
    for i, reuse_tokens in enumerate(reuse_seq_tokens):
        pos = find_subsequence(prompt_token, reuse_tokens[1:])
        assert pos > -1, f"pos = {pos}"
        if verbose:
            print(pos, len(reuse_tokens), reuse_tokens)
        # reuse_seq_token_offset.append((i, pos, len(reuse_tokens) - 1))
        reuse_seq_token_offset.append((pos, len(reuse_tokens) - 1))

    return reuse_seq_token_offset


def generate_prompt(num=1, select=2, question="who are you?", verbose=False):
    if not isinstance(question, list):
        question = [question] * num
    # question = 'Please answer the question: tell me about Taylor?'
    prompts = []
    for _ in range(num):
        random_sample = random.sample(kg_seq_list, select)
        kg_seqs = ', '.join(random_sample)
        prompt = f'{system_prompt} {kg_seqs},\n {question[_]}'
        if verbose:
            print(f"prompt:{prompt!r}")
        prompts.append(prompt)

    return prompts


def generate_meta(prompts, question="who are you?", verbose=False):
    if not isinstance(question, list):
        question = [question] * len(prompts)

    reuse_metas = []

    system_prompt_token = encode(system_prompt)
    system_prompt_token_offset = (0, len(system_prompt_token))

    for i, prompt in enumerate(prompts):
        reuse_sequences = get_kg_sequences(prompt=prompt,
                                           kg_start_str=system_prompt,
                                           kg_end_str=f' {question[i]}',
                                           verbose=False)

        reuse_seq_token_offset = [
            system_prompt_token_offset
        ] + get_reuse_token_range(
            prompt=prompt, reuse_seqs=reuse_sequences, verbose=False)

        if verbose:
            print(f'reuse_sequences: {reuse_sequences!r}')
            print(f'reuse_seq_token_offset: {reuse_seq_token_offset!r}')
            print()

        reuse_meta_prompt = {
            'kg_seqs': reuse_sequences,
            'kg_seq_token_offset': reuse_seq_token_offset,
        }
        reuse_metas.append(reuse_meta_prompt)

    return reuse_metas


def generate(llm: LLM, prompt, sampling_params, reuse_meta, info=""):
    print(f'\n################ generate {info} ################')
    # print(type(prompt), len(prompt))
    # print('prompt:', prompt)
    # print_text(f"\nReuse Meta: {reuse_meta!r}\n", color='red')
    # print_text(f"\nPrompt: {prompt!r}\n", color='yellow')

    outputs = llm.generate(prompts=prompt,
                           sampling_params=sampling_params,
                           prompt_token_ids=None,
                           reuse_meta=reuse_meta)
    responses = []
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        # print_text(f"\nGenerated text: {generated_text!r}\n", color='green')
        responses.append(generated_text)
    print()

    return responses


class LLMM:

    def __init__(self) -> None:
        llm = LLM(
            model=model_name,
            tensor_parallel_size=TENSOR_PARALLEL,
            gpu_memory_utilization=0.85,
            tokenizer_mode='auto',
            enable_prefix_caching=args.prefix,
            enable_reuse=args.reuse,
        )
        self.llm = llm


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--reuse',
                        action='store_true',
                        help='Set this flag to reuse')
    parser.add_argument('--prefix',
                        action='store_true',
                        help='Set this flag to prefix')
    parser.add_argument('--prompts', type=int, default=10)
    parser.add_argument('--kg', type=int, default=30)
    # parser.add_argument('--normal', action='store_true', help='Set this flag to normal')

    args = parser.parse_args()
    print(args)
    time.sleep(3)

    from utils.llm_env import VllmEnv

    vllm_llama = VllmEnv('vllm_llama2:13b',
                         tensor_parallel=2,
                         cuda_visible_devices="0,1")

    vllm_llama.complete("hello world")
    exit(0)

    # model_name = "/home/hdd/model/vicuna-7b-v1.5"
    # model_name = "/home/hdd/model/Qwen1.5-0.5B"
    # model_name = '/home/hdd/model/llama2-7b-hf'
    # model_name = '/home/hdd/model/llama2-70b-chat-hf'
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    model_name = '/home/hdd/model/LLama-2-7b-chat-hf'
    # model_name = '/home/hdd/model/LLama-2-7b-hf'

    # os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    os.environ["VLLM_LOGGING_LEVEL"] = "WARN"
    model_name = '/home/hdd/model/LLama-2-13b-chat-hf'
    # model_name = '/home/hdd/model/LLama-2-13b-hf'

    # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    # model_name = '/home/hdd/model/LLama-2-70b-chat-hf'
    # model_name = '/home/hdd/model/LLama-2-70b-hf'

    # global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # print(f'system_prompt: {system_prompt!r}')
    # print(f'system_prompt_offset: {system_prompt_token_offset} {system_prompt_token}')
    # print()

    sampling_params = SamplingParams(
        temperature=0,
        top_p=0.95,
        max_tokens=5,
        #  max_query_len=2
    )

    TENSOR_PARALLEL = len(os.environ["CUDA_VISIBLE_DEVICES"].split(','))

    llm = LLMM().llm

    question = "please summary the sentences."

    number_prompts = args.prompts
    kg_select = args.kg
    question = ["Tell me about Talyor?", "Tell me about Sanzo?"]
    question = question * (number_prompts // len(question))
    # question = ["Tell me about Talyor?", "Tell me about Talyor?"]
    prompts = generate_prompt(num=number_prompts,
                              select=kg_select,
                              question=question,
                              verbose=False)
    prompt_metas = generate_meta(prompts, question, verbose=False)

    response = generate(llm, 'hello world', sampling_params, reuse_meta=None)
    print(response)
    exit(0)

    responses = []
    time_lists = []
    time_cost = -time.time()
    for i, (prompt, meta) in enumerate(zip(prompts, prompt_metas)):
        time_one = -time.time()
        # print(f"prompt: {prompt!r}")
        # print_text(f'{meta!r}\n', color='red')

        responses += generate(llm, prompt, sampling_params, meta,
                              f'round({i})')

        # responses += generate(llm, 'who are you?', sampling_params, None, f'round({i})')
        time_one += time.time()
        # print_text(f'time_cost: {time_one:.3f}\n', color='blue')
        time_lists.append(time_one)
        # generate(llm, 'who are you?', None, f'round({i})')

    time_cost += time.time()
    for prompt, meta, response, time_one in zip(prompts, prompt_metas,
                                                responses, time_lists):
        print_text(f'{meta!r}\n', color='red')
        print_text(f'{prompt!r}\n', color='yellow')
        print_text(f'{response!r}\n', color='green')
        print_text(f'time_cost: {time_one:.3f}\n', color='blue')
        print()
    avg_time = np.average(time_lists[3:])
    print(f"generate {len(prompts)} cost {time_cost:.3f}s avg {avg_time:.3f}s")
