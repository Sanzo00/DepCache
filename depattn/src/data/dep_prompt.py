import gc
from dataclasses import dataclass  # noqa
from multiprocessing import Pool
import multiprocessing
import time
import torch
from torch import nn  # noqa
from torch.nn import functional as F  # noqa
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer  # noqa

from typing import Dict, List, Optional, Literal, TypedDict  # noqa
# from llama_index.core.utils import print_text
# import networkx as nx

from utils import get_date_now
from depattn.trie import Trie
# from utils import read_json
from depattn.dep_prompt import DepPrompt


class DepPromptAttentionRawDataset:

    def __init__(self, fp: str, tokenizer: PreTrainedTokenizer,
                 max_length: int):
        self.fp = fp
        self.tokenizer = tokenizer
        self.raw_dataset = []
        self.max_length = max_length

    def process_one_data(self, item):
        all_time = -time.time()

        # prompt = item['prompt']  # noqa
        preamble = item['preamble']
        context = item['context']
        query = item['query']
        # answer = item['answer']
        # question = item['question']
        generated = item['generated']

        if 'eos_token' in self.tokenizer.special_tokens_map:
            eos_token = self.tokenizer.special_tokens_map['eos_token']

            if not generated.endswith(eos_token):
                generated += eos_token

        dep_prompt = DepPrompt(tokenizer=self.tokenizer,
                               system=preamble,
                               context=context,
                               query=query,
                               answer=generated)

        ##############################
        # input_ids = dep_prompt.input_ids

        # carefully for the parameter, (id, answer, generate)
        # dep_prompt.id = id
        # dep_prompt.answer = answer
        # dep_prompt.generated = generated
        # dep_prompt.question = query
        # dep_prompt.prompt = prompt

        pre_num_tokens = len(
            dep_prompt.input_ids) - dep_prompt.get_answer_length()
        dep_prompt.labels = [-100
                             ] * pre_num_tokens + dep_prompt.answer.input_ids
        # labels = [-100] * len(prompt_inupt_ids) + ans_input_ids
        ##############################
        all_time += time.time()
        # print(f'all_time: {all_time:.3f}')
        return dep_prompt

    def check_parall_process_data(self):
        self.raw_dataset.clear()

        from utils import read_json
        data = read_json(self.fp)

        data = data[:10]

        items = []

        cpu_count = multiprocessing.cpu_count()
        cpu_count = max(cpu_count - 5, 1)

        # # method1
        # with Pool(processes=cpu_count) as pool:
        #     # 使用 imap_unordered 实现进度显示 imap_unordered
        #     for result in tqdm(pool.imap(self.process_one_data, data), total=len(data), desc='parallel process data: '):
        #         items.append(result)

        # method2
        with Pool(processes=cpu_count) as pool:
            results = pool.map(self.process_one_data, data)
        for item in results:
            items.append(item)

        check_items: List[DepPrompt] = []

        for item in data:
            ret = self.process_one_data(item)
            check_items.append(ret)

        for itema, itemb in zip(items, check_items):
            assert itema['id'] == itemb['id']
            assert itema['prompt'] == itemb['prompt']
            assert itema['old_prompt'] == itemb['old_prompt']
            assert itema['answers'] == itemb['answers']
            assert itema['generated'] == itemb['generated']
            assert itema['labels'] == itemb['labels']
            assert itema['block_num_tokens'] == itemb['block_num_tokens']
            assert itema['input_ids'] == itemb['input_ids']
            assert itema['dep_edges'] == itemb['dep_edges']
            assert itema['block_node_orders'] == itemb['block_node_orders']

            print('input_ids, A:', itema['input_ids'][:3])
            print('input_ids, B:', itemb['input_ids'][:3])

            print('dep_edges, A:', itema['dep_edges'][:3])
            print('dep_edges, B:', itemb['dep_edges'][:3])

            print('block_node_orders, A:', itema['block_node_orders'][:3])
            print('block_node_orders, B:', itemb['block_node_orders'][:3])

            print('answers, A:', itema['answers'][:3])
            print('answers, B:', itemb['answers'][:3])

    def load_dataset(self):
        # self.check_parall_process_data()
        print("load_dataset time", get_date_now())
        self.raw_dataset.clear()

        from utils import read_json
        data = read_json(self.fp)

        cpu_count = max(multiprocessing.cpu_count() - 3, 1)

        with Pool(processes=cpu_count) as pool:
            results = pool.map(self.process_one_data, data)

        items: List[DepPrompt] = [item for item in results]

        # self.raw_dataset.extend(
        #     [i for i in items if len(i['input_ids']) < self.max_length])

        self.raw_dataset.extend(
            [i for i in items if len(i.input_ids) < self.max_length])


class DepPromptAttentionDataset(Dataset):

    def __init__(self, dataset: DepPromptAttentionRawDataset,
                 train_prompt: bool):
        super().__init__()
        self.dataset = dataset
        self.gc_counter = 0
        self.train_prompt = train_prompt

    def __len__(self) -> int:
        return len(self.dataset.raw_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # print_text(f"load data {idx}\n", color='green')
        self.gc_counter += 1

        # if self.gc_counter % 2 == 0:
        if self.gc_counter % 256 == 0:
            torch.cuda.empty_cache()
            gc.collect()

        item: DepPrompt = self.dataset.raw_dataset[idx]
        attention_mask = item.compute_attention_mask_inner()
        return {
            "attention_mask":
            attention_mask,
            "input_ids":
            torch.tensor(data=[item.input_ids], dtype=torch.int64),
            "labels":
            torch.tensor(data=[
                item.labels if not self.train_prompt else item.input_ids
            ],
                         dtype=torch.int64)
        }


def get_dataset(fp: str, tokenizer: PreTrainedTokenizer, max_length: int,
                train_prompt: bool) -> DepPromptAttentionDataset:
    dataset = DepPromptAttentionRawDataset(fp=fp,
                                           tokenizer=tokenizer,
                                           max_length=max_length)
    dataset.load_dataset()
    return DepPromptAttentionDataset(dataset=dataset,
                                     train_prompt=train_prompt)


if __name__ == '__main__':

    model_name = [
        '/home/hdd/model/Meta-Llama-3-8B-Instruct',
        '/home/hdd/model/Llama3.1-8B-Instruct-hf',
        '/home/hdd/model/Mistral-7B-Instruct-v0.3',
        '/home/hdd/model/Qwen2.5-7B-Instruct',
    ]

    for model in model_name:

        tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=model, use_fast=False)
        print(model)
        print(tokenizer.special_tokens_map)
        print()

        # Llama-3-8B: 'eos_token': '<|eot_id|>'
        # Llama3.1-8B-Instruct-hf: 'eos_token': '<|end_of_text|>'
        # Mistral-7B: 'eos_token': '</s>'
        # Qwen2.5-7B: 'eos_token': '<|im_end|>'

    ################################################

    input_ids_list = [[1, 2, 3], [1, 2, 4], [1, 2, 3, 5]]
    trie = Trie.build(input_ids_list)
    dfs_order = trie.dfs_order()
    dfs_order_input_id = trie.dfs_order_input_ids()
    topo_order = trie.topo_order()
    topo_order_input_id = trie.topo_order_input_ids()

    dep_edges = trie.dep_edge()

    print('dfs_order', dfs_order)
    print('dfs_order_input_id', dfs_order_input_id)

    print('topo_order', topo_order)
    print('topo_order_input_id', topo_order_input_id)
    print('dep_edges', dep_edges)

    node_pos = {x: i for i, x in enumerate(dfs_order)}
    new_dep_edges = []
    for i, j in dep_edges:
        ii, jj = node_pos[i], node_pos[j]
        new_dep_edges.append((ii, jj))
        # print(ii, jj)
    print('dep_edges', new_dep_edges)
