import os
from llama_index.core.utils import print_text
import time
import argparse
import numpy as np
from utils.base import get_date_now
from data.rgb_info import (checkanswer, get_accuracy)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--reuse',
                        action='store_true',
                        help='Set this flag to reuse')
    parser.add_argument('--prefix',
                        action='store_true',
                        help='Set this flag to prefix')
    # parser.add_argument('--prompts', type=int, default=10)
    # parser.add_argument('--kg', type=int, default=30)
    parser.add_argument('--mode', type=str, default='normal')
    parser.add_argument('--cuda',
                        type=str,
                        default='0',
                        help='cuda device number. (e.g. "0", "0,1")')
    # parser.add_argument('--start', type=int, default=None)
    # parser.add_argument('--end', type=int, default=None)
    parser.add_argument('--idx', type=int, default=None)

    # parser.add_argument('--normal', action='store_true', help='Set this flag to normal')

    args = parser.parse_args()

    if args.mode == 'reuse':
        args.reuse = True
    if args.mode == 'prefix':
        args.prefix = True

    print(args)

    # time.sleep(3)

    # model_name = "/home/hdd/model/vicuna-7b-v1.5"
    # model_name = "/home/hdd/model/Qwen1.5-0.5B"
    # model_name = '/home/hdd/model/llama2-7b-hf'
    # model_name = '/home/hdd/model/llama2-70b-chat-hf'

    # os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    # model_name = '/home/hdd/model/LLama-2-7b-chat-hf'

    # model_name = '/home/hdd/model/LLama-2-7b-hf'

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda
    os.environ["VLLM_LOGGING_LEVEL"] = 'WARN'
    # os.environ["VLLM_LOGGING_LEVEL"] = 'INFO'

    model_name = '/home/hdd/model/LLama-2-13b-chat-hf'
    # model_name = '/home/hdd/model/LLama-2-13b-hf'

    # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    # model_name = '/home/hdd/model/LLama-2-70b-chat-hf'
    # model_name = '/home/hdd/model/LLama-2-70b-hf'

    import json
    in_file = '../utils/vllm_prompts.json'

    with open(in_file, 'r') as f:
        prompt_metas = json.load(f)

    # print(prompt_metas[0])
    print('prompt_metas:', len(prompt_metas), type(prompt_metas))

    from data.rgb_info import get_rgb_info

    questions, answers, ids = get_rgb_info(
        'query',
        'answer',
        'id',
        data_file='/home/hdd/dataset/kg-data/rgb/en_generate.json')

    print(f'questions: {len(questions)}, answers: {len(answers)}')

    assert len(prompt_metas) == len(questions) == len(answers)

    from vllm import LLM, SamplingParams

    sampling_params = SamplingParams(
        temperature=0,
        top_p=0.95,
        # max_tokens=2048,
        max_tokens=100,
        #  max_query_len=2
    )

    TENSOR_PARALLEL = len(args.cuda.split(','))

    llm = LLM(
        model=model_name,
        tensor_parallel_size=TENSOR_PARALLEL,
        gpu_memory_utilization=0.9,
        tokenizer_mode='auto',
        enable_prefix_caching=args.prefix,
        enable_reuse=args.reuse,
    )

    all_labels = []
    all_ttft_time = []
    all_generate_time = []
    all_wait_scheduled_time = []

    output_metas = []

    if args.idx is not None:
        assert args.idx < len(prompt_metas)
        print(f"process {args.idx} sample.")
        first_prompt_meta = prompt_metas[args.idx * 2]
        first_id = ids[args.idx * 2]
        first_question = questions[args.idx * 2]
        first_answer = answers[args.idx * 2]

        second_prompt_meta = prompt_metas[args.idx * 2 + 1]
        second_id = ids[args.idx * 2 + 1]
        second_question = questions[args.idx * 2 + 1]
        second_answer = answers[args.idx * 2 + 1]

        prompt_metas = [first_prompt_meta, second_prompt_meta]
        ids = [first_id, second_id]
        questions = [first_question, second_question]
        answers = [first_answer, second_answer]

        # prompt_metas = [second_prompt_meta, first_prompt_meta]
        # ids = [second_id, first_id]
        # questions = [second_question, first_question]
        # answers = [second_answer, first_answer]

    print("samples: ", len(prompt_metas))
    for meta, id, question, answer in zip(prompt_metas, ids, questions,
                                          answers):
        prompt = meta['prompt']
        reuse_seqs = meta['kg_seqs']
        reuse_seq_token_offset = meta['kg_seq_token_offset']

        meta['blocks_to_copy_with_offset'] = None

        # reuse_meta_prompt = {
        #         'kg_seqs': reuse_sequences,
        #         'kg_seq_token_offset': reuse_seq_token_offset,
        #     }

        time_one = -time.time()

        # outputs = generate(llm, prompt, sampling_params, meta, f'round({i})')

        outputs = llm.generate(prompts=prompt,
                               sampling_params=sampling_params,
                               prompt_token_ids=None,
                               reuse_meta=meta)

        response = outputs[0].outputs[0].text
        print_text(f'vllm_prompt:\n{prompt}\n', 'yellow')
        print_text(f'vllm_response:\n{response}\n', 'green')

        label = checkanswer(response, answer)
        all_labels.append(label)

        # print_text(f"{info}, label_{id}: {label}\n", color='green')
        # response = label

        metrics = outputs[0].metrics
        # print('metrics: ', metrics)
        arrival_time = metrics.arrival_time
        last_token_time = metrics.last_token_time
        first_scheduled_time = metrics.first_scheduled_time
        first_token_time = metrics.first_token_time
        time_in_queue = metrics.time_in_queue
        finished_time = metrics.finished_time

        ttft_time = first_token_time - first_scheduled_time
        generate_time = finished_time - first_scheduled_time
        wait_scheduled_time = first_scheduled_time - arrival_time

        all_ttft_time.append(ttft_time)
        all_generate_time.append(generate_time)
        all_wait_scheduled_time.append(wait_scheduled_time)

        print_text(
            f"generate_time: {generate_time:.5f}s, ttft_time: {ttft_time:.5f}s, wait_scheduled_time: {wait_scheduled_time:.5f}s, time_in_queue: {time_in_queue:.5f}s\n",
            color='red')

        time_one += time.time()
        print(f"process one question cost {time_one:.3f}")

        print_text(f"id: {id}\n", color='yellow')
        print_text(f"question: {question}\n", color='yellow')
        print_text(f"answer: {answer}\n", color='yellow')
        print_text(f"label: {label}\n", color='yellow')

        output_meta = {
            'prompt': prompt,
            'response': response,
            'id': id,
            'question': question,
            'answer': answer,
            'label': label,
            'generate_time': generate_time,
            'ttft_time': ttft_time,
            'wait_scheduled_time': wait_scheduled_time,
            'time_in_queue': time_in_queue,
        }
        output_metas.append(output_meta)

        # exit(0)

        # break
        # print_text(f'time_cost: {time_one:.3f}\n', color='blue')
        # time_lists.append(time_one)
        # generate(llm, 'who are you?', None, f'round({i})')

    acc = get_accuracy(all_labels)
    print(f"accuracy {acc}")

    avg_ttft_time = np.average(all_ttft_time[3:])
    avg_generate_time = np.average(all_generate_time[3:])
    avg_wait_scheduled_time = np.average(all_wait_scheduled_time[3:])

    all_meta = {
        'acc': acc,
        'avg_ttft': avg_ttft_time,
        'avg_generate': avg_generate_time,
        'avg_wait_scheduled': avg_wait_scheduled_time,
    }

    output_metas = [all_meta] + output_metas

    import json

    out_file = f'./log/vllm_output_{args.mode}_{args.idx}_{get_date_now()}.json'

    with open(out_file, 'w') as f:
        json.dump(output_metas, f, indent=2)

    print(f'save to {out_file}')
