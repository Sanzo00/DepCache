import gc
import json  # noqa
import sys  # noqa
import numpy as np
from tqdm import tqdm  # noqa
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
import networkx as nx


# import torch
# from typing import Union, List
# torch.set_printoptions(profile="full")
def make_dep_attention_for_llama3(
        ins, tokenizer: PreTrainedTokenizer) -> torch.Tensor:
    # prompt = ins['prompt']
    # print_text(f'{prompt}\n', color='yellow')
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
    last_num_tokens = block_num_tokens[-2] + block_num_tokens[-1]

    # query_generated_tokens = block_input_ids[-last_num_tokens:]
    # query_generated_tokens_str = tokenizer.decode(
    #     token_ids=query_generated_tokens)
    # print("query_and_generated:")
    # print_text(f"{query_generated_tokens_str}\n", color='green')

    block_masks.append(
        torch.tril(torch.ones((last_num_tokens, last_num_tokens),
                              dtype=torch.bool),
                   diagonal=0))

    attention_mask = torch.block_diag(*block_masks)
    assert attention_mask.size(1) == total_tokens
    attention_mask[-last_num_tokens:, :total_tokens - last_num_tokens] = 1

    attention_mask = attention_mask.to(dtype=torch.bfloat16)
    attention_mask = 1.0 - attention_mask
    attention_mask = attention_mask.masked_fill_(
        mask=attention_mask.to(dtype=torch.bool),
        value=torch.finfo(torch.bfloat16).min)
    return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)


def make_dep_attention_for_llama3_new(
        ins, tokenizer: PreTrainedTokenizer) -> torch.Tensor:
    # prompt = ins['prompt']
    # print_text(f'{prompt}\n', color='yellow')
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
    last_num_tokens = block_num_tokens[-2] + block_num_tokens[-1]

    # query_generated_tokens = block_input_ids[-last_num_tokens:]
    # query_generated_tokens_str = tokenizer.decode(
    #     token_ids=query_generated_tokens)
    # print("query_and_generated:")
    # print_text(f"{query_generated_tokens_str}\n", color='green')

    block_masks.append(
        torch.tril(torch.ones((last_num_tokens, last_num_tokens),
                              dtype=torch.bool),
                   diagonal=0))

    attention_mask = torch.block_diag(*block_masks)
    assert attention_mask.size(1) == total_tokens
    attention_mask[-last_num_tokens:, :total_tokens - last_num_tokens] = 1
    # 让preamble被后面的每个block关注

    attention_mask[preamble_num_tokens:total_tokens -
                   last_num_tokens, :preamble_num_tokens] = 1

    #断言检查生成的掩码矩阵，循环检查每一个block(block内部没有验证，因为block内部也有注意力挖空的部分) 下三角除了自己和preamble是1，其他都是0
    block_token_offset = [0] + block_num_tokens
    block_token_offset = np.cumsum(block_token_offset).tolist()
    for b_idx, num_block in enumerate(block_num_tokens[1:-2], 1):
        start_idx = block_token_offset[b_idx]
        end_idx = block_token_offset[b_idx + 1]
        block_mask = attention_mask[start_idx:end_idx, start_idx:end_idx]
        print('start verify ...')
        # assert torch.all(block_mask == 1)
        print('pass self')
        assert torch.all(
            attention_mask[start_idx:end_idx, :preamble_num_tokens] == 1)
        print('pass preamble')
        assert torch.all(attention_mask[start_idx:end_idx,
                                        preamble_num_tokens:start_idx] == 0)
        print('pass dep')

    attention_mask = attention_mask.to(dtype=torch.bfloat16)
    attention_mask = 1.0 - attention_mask
    attention_mask = attention_mask.masked_fill_(
        mask=attention_mask.to(dtype=torch.bool),
        value=torch.finfo(torch.bfloat16).min)
    return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)


class Trie:

    def __init__(self, idx=-1):
        self.graph = nx.DiGraph()
        self.root = 'root'
        self.node_idx = {'root': idx}
        self.idx = idx + 1
        self.graph.add_node(idx, input_id=idx)
        self.leaf = []
        self.dfs_order_cache = None
        self.topo_order_cache = None

    @classmethod
    def build(cls, input_ids_list: List[List[int]]):
        trie = cls(idx=-1)
        for input_ids in input_ids_list:
            trie.insert(input_ids)
        return trie

    def remove_root(self):
        if self.root:
            old_node_nums = self.graph.number_of_nodes()
            old_edge_nums = self.graph.number_of_edges()
            self.graph.remove_node(self.node_idx[self.root])
            assert self.graph.number_of_edges(
            ) == old_edge_nums - 1, f'old_edge_num {old_edge_nums}, new_edge_num {self.graph.number_of_edges()}'
            assert self.graph.number_of_nodes(
            ) == old_node_nums - 1, f'old_node_num {old_node_nums}, new_node_num {self.graph.number_of_nodes()}'
            self.root = None
        else:
            print('alrealdy remove the root node.')

    def insert(self, input_ids: List[int]):
        assert self.root, 'root has been remove, please rebuild the trie!'
        curr_node = self.root
        curr_node_idx = self.node_idx[curr_node]
        for input_id in input_ids:
            next_node = f"{curr_node}_{input_id}"

            if next_node not in self.node_idx:
                self.node_idx[next_node] = self.idx
                self.graph.add_node(self.idx, input_id=input_id)
                self.graph.add_edge(curr_node_idx, self.idx)
                self.idx += 1
            curr_node = next_node
            curr_node_idx = self.node_idx[curr_node]
        self.graph.nodes[curr_node_idx]["is_word"] = True
        self.leaf.append(curr_node_idx)

    def __len__(self):
        if self.root:
            self.remove_root()
        return self.graph.number_of_nodes()

    def dfs_order(self):
        if self.dfs_order_cache is None:
            if self.root:
                self.remove_root()
            self.dfs_order_cache = list(nx.dfs_preorder_nodes(self.graph))
        return self.dfs_order_cache

    def topo_order(self):
        if self.topo_order_cache is None:
            if self.root:
                self.remove_root()
            self.topo_order_cache = list(
                nx.lexicographical_topological_sort(self.graph))
        return self.topo_order_cache

    def dfs_order_input_ids(self):
        dfs_nodes = self.dfs_order()
        dfs_input_ids = [
            self.graph.nodes[node_id]['input_id'] for node_id in dfs_nodes
        ]
        return dfs_input_ids

    def topo_order_input_ids(self):
        topo_nodes = self.topo_order()
        topo_input_ids = [
            self.graph.nodes[node_id]['input_id'] for node_id in topo_nodes
        ]
        return topo_input_ids

    def dep_edge(self):
        if self.root:
            self.remove_root()
        reverse_subgraph = self.graph.reverse()
        topo_order = self.topo_order()
        ancestor_graph = nx.transitive_closure_dag(reverse_subgraph,
                                                   topo_order=list(
                                                       reversed(topo_order)))
        return [e for e in ancestor_graph.edges]


class DepAttentionRawDataset:

    def __init__(self, fp: str, tokenizer: PreTrainedTokenizer,
                 max_length: int):
        self.fp = fp
        self.tokenizer = tokenizer
        self.raw_dataset = []
        self.max_length = max_length

    # @staticmethod
    # def process_subgraph(subgraph_input_ids):
    #     subgraph_trie = Trie.build(subgraph_input_ids)
    #     dfs_order_input_ids = subgraph_trie.dfs_order_input_ids()
    #     subgraph_input_ids_num = sum(len(x) for x in subgraph_input_ids)
    #     assert subgraph_input_ids_num >= len(dfs_order_input_ids)
    #     dep_edge = subgraph_trie.dep_edge()
    #     block_node_order = subgraph_trie.dfs_order()
    #     return dfs_order_input_ids, len(dfs_order_input_ids), dep_edge, block_node_order

    def process_one_data(self, item):
        all_time = -time.time()
        prompt = item['prompt']  # noqa
        preamble = item['preamble']
        query = item['query']
        context = item['context']
        # question = item['question']
        answer = item['answer']
        generated = item['generated']

        if 'eos_token' in self.tokenizer.special_tokens_map:
            eos_token = self.tokenizer.special_tokens_map['eos_token']

            if not generated.endswith(eos_token):
                generated += eos_token

        block_num_tokens = []
        dep_edges = []
        block_node_orders = []
        sys_input_ids = self.tokenizer.encode(preamble,
                                              add_special_tokens=False)
        block_num_tokens.append(len(sys_input_ids))

        # 计算每个子图的每个kg sequence的token
        context_input_ids = [[
            self.tokenizer.encode(seq, add_special_tokens=False)
            for seq in subgraph
        ] for subgraph in context]
        # 将每个子图的dfs序列作为新的token序列
        context_dfs_input_ids = []

        for subgraph_input_ids in context_input_ids:
            # 将子图的kg sequence的token序列，插入到一个字典树上
            build_cost = -time.time()
            subgraph_trie = Trie.build(subgraph_input_ids)
            build_cost += time.time()
            # print(f'build_cost: {build_cost:.3f}')

            dfs_order_input_ids = subgraph_trie.dfs_order_input_ids()

            subgraph_input_ids_num = sum(len(x) for x in subgraph_input_ids)
            assert subgraph_input_ids_num >= len(dfs_order_input_ids)
            context_dfs_input_ids.extend(dfs_order_input_ids)
            block_num_tokens.append(len(dfs_order_input_ids))

            # 计算子图的反向传递闭包，用于后续计算每个子图的attention mask
            dep_cost = -time.time()
            dep_edges.append(subgraph_trie.dep_edge())
            dep_cost += time.time()
            # print(f'dep_cost: {dep_cost:.3f}')

            # 记录每个子图dfs序列，用于后续计算子图的attention mask
            block_node_orders.append(subgraph_trie.dfs_order())

        # def process_subgraphs_in_parallel(context_input_ids):
        # with Pool(processes=20) as pool:  # 根据CPU核数调整processes数量
        #     results = pool.map(DepAttentionRawDataset.process_subgraph, context_input_ids)

        # for dfs_order_input_ids, num_tokens, dep_edge, block_node_order in results:
        #     context_dfs_input_ids.extend(dfs_order_input_ids)
        #     block_num_tokens.append(num_tokens)
        #     dep_edges.append(dep_edge)
        #     block_node_orders.append(block_node_order)

        query_input_ids = self.tokenizer.encode(query,
                                                add_special_tokens=False)
        block_num_tokens.append(len(query_input_ids))

        ans_input_ids = self.tokenizer.encode(generated,
                                              add_special_tokens=False)
        block_num_tokens.append(len(ans_input_ids))

        # input_ids = sys_input_ids + query_input_ids + ans_input_ids
        # labels = [-100] * len(sys_input_ids + query_input_ids) + ans_input_ids
        prompt_inupt_ids = sys_input_ids + context_dfs_input_ids + query_input_ids
        input_ids = prompt_inupt_ids + ans_input_ids
        labels = [-100] * len(prompt_inupt_ids) + ans_input_ids

        # 计算新的token序列对应的文本
        dep_prompt = self.tokenizer.decode(prompt_inupt_ids)
        # print_text(f'{prompt}\n', color='green')
        # print_text(f'{dep_prompt}\n', color='yellow')

        assert sum(block_num_tokens) == len(input_ids)

        all_time += time.time()
        # print(f'all_time: {all_time:.3f}')

        # items.append({
        #     "id": item['id'],
        #     "prompt": dep_prompt,
        #     "old_prompt": prompt,
        #     "answers": answer,
        #     "generated": generated,
        #     "input_ids": input_ids,
        #     "labels": labels,
        #     "block_num_tokens": block_num_tokens,
        #     "dep_edges": dep_edges,
        #     "block_node_orders": block_node_orders,
        # })

        return {
            "id": item['id'],
            "prompt": dep_prompt,
            "old_prompt": prompt,
            "answers": answer,
            "generated": generated,
            "input_ids": input_ids,
            "labels": labels,
            "block_num_tokens": block_num_tokens,
            "dep_edges": dep_edges,
            "block_node_orders": block_node_orders,
        }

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

        check_items = []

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
        from utils import get_date_now
        print("load_dataset time", get_date_now())
        self.raw_dataset.clear()

        from utils import read_json
        data = read_json(self.fp)

        items = []

        cpu_count = multiprocessing.cpu_count()
        cpu_count = max(cpu_count - 5, 1)
        # print('cpu_count', cpu_count)

        # with Pool(processes=75) as pool:
        #     # 使用 imap_unordered 实现进度显示 imap_unordered
        #     for result in tqdm(pool.imap(self.process_one_data, data), total=len(data)):
        #         items.append(result)

        with Pool(processes=cpu_count) as pool:
            results = pool.map(self.process_one_data, data)
        for item in results:
            items.append(item)

        #### old code for sequence process data
        # for item in tqdm(data, total=len(data), desc='load dataset...'):
        #     all_time = -time.time()
        #     prompt = item['prompt']  # noqa
        #     preamble = item['preamble']
        #     query = item['query']
        #     context = item['context']
        #     # question = item['question']
        #     answer = item['answer']
        #     generated = item['generated']

        #     if self.tokenizer.special_tokens_map['eos_token'] == '</s>':
        #         generated += '</s>'
        #     elif self.tokenizer.special_tokens_map['eos_token'] == '<|eot_id|>':
        #         generated += '<|eot_id|>'

        #     # if not generated.endswith('<|eot_id|>'):
        #     #     generated += '<|eot_id|>'

        #     block_num_tokens = []
        #     dep_edges = []
        #     block_node_orders = []
        #     sys_input_ids = self.tokenizer.encode(preamble,
        #                                           add_special_tokens=False)
        #     block_num_tokens.append(len(sys_input_ids))

        #     # 计算每个子图的每个kg sequence的token
        #     context_input_ids = [[
        #         self.tokenizer.encode(seq, add_special_tokens=False)
        #         for seq in subgraph
        #     ] for subgraph in context]
        #     # 将每个子图的dfs序列作为新的token序列
        #     context_dfs_input_ids = []

        #     for subgraph_input_ids in context_input_ids:
        #         # 将子图的kg sequence的token序列，插入到一个字典树上
        #         build_cost = -time.time()
        #         subgraph_trie = Trie.build(subgraph_input_ids)
        #         build_cost += time.time()
        #         # print(f'build_cost: {build_cost:.3f}')

        #         dfs_order_input_ids = subgraph_trie.dfs_order_input_ids()

        #         subgraph_input_ids_num = sum(
        #             len(x) for x in subgraph_input_ids)
        #         assert subgraph_input_ids_num >= len(dfs_order_input_ids)
        #         context_dfs_input_ids.extend(dfs_order_input_ids)
        #         block_num_tokens.append(len(dfs_order_input_ids))

        #         # 计算子图的反向传递闭包，用于后续计算每个子图的attention mask
        #         dep_cost = -time.time()
        #         dep_edges.append(subgraph_trie.dep_edge())
        #         dep_cost += time.time()
        #         # print(f'dep_cost: {dep_cost:.3f}')

        #         # 记录每个子图dfs序列，用于后续计算子图的attention mask
        #         block_node_orders.append(subgraph_trie.dfs_order())

        #     # def process_subgraphs_in_parallel(context_input_ids):
        #     # with Pool(processes=20) as pool:  # 根据CPU核数调整processes数量
        #     #     results = pool.map(DepAttentionRawDataset.process_subgraph, context_input_ids)

        #     # for dfs_order_input_ids, num_tokens, dep_edge, block_node_order in results:
        #     #     context_dfs_input_ids.extend(dfs_order_input_ids)
        #     #     block_num_tokens.append(num_tokens)
        #     #     dep_edges.append(dep_edge)
        #     #     block_node_orders.append(block_node_order)

        #     query_input_ids = self.tokenizer.encode(query,
        #                                             add_special_tokens=False)
        #     block_num_tokens.append(len(query_input_ids))

        #     ans_input_ids = self.tokenizer.encode(generated,
        #                                           add_special_tokens=False)
        #     block_num_tokens.append(len(ans_input_ids))

        #     # input_ids = sys_input_ids + query_input_ids + ans_input_ids
        #     # labels = [-100] * len(sys_input_ids + query_input_ids) + ans_input_ids
        #     prompt_inupt_ids = sys_input_ids + context_dfs_input_ids + query_input_ids
        #     input_ids = prompt_inupt_ids + ans_input_ids
        #     labels = [-100] * len(prompt_inupt_ids) + ans_input_ids

        #     # 计算新的token序列对应的文本
        #     dep_prompt = self.tokenizer.decode(prompt_inupt_ids)
        #     # print_text(f'{prompt}\n', color='green')
        #     # print_text(f'{dep_prompt}\n', color='yellow')

        #     assert sum(block_num_tokens) == len(input_ids)

        #     all_time += time.time()
        #     print(f'all_time: {all_time:.3f}\n')

        #     items.append({
        #         "id": item['id'],
        #         "prompt": dep_prompt,
        #         "old_prompt": prompt,
        #         "answers": answer,
        #         "generated": generated,
        #         "input_ids": input_ids,
        #         "labels": labels,
        #         "block_num_tokens": block_num_tokens,
        #         "dep_edges": dep_edges,
        #         "block_node_orders": block_node_orders,
        #     })

        self.raw_dataset.extend(
            [i for i in items if len(i['input_ids']) < self.max_length])


class DepAttentionDataset(Dataset):

    def __init__(self, dataset: DepAttentionRawDataset, train_prompt: bool):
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
        item = self.dataset.raw_dataset[idx]
        # print(item['generated'])
        attention_mask = make_dep_attention_for_llama3(
            ins=self.dataset.raw_dataset[idx],
            tokenizer=self.dataset.tokenizer)
        return {
            "attention_mask":
            attention_mask,
            "input_ids":
            torch.tensor(data=[item["input_ids"]], dtype=torch.int64),
            "labels":
            torch.tensor(data=[
                item["labels"] if not self.train_prompt else item["input_ids"]
            ],
                         dtype=torch.int64)
        }


def get_dataset(fp: str, tokenizer: PreTrainedTokenizer, max_length: int,
                train_prompt: bool) -> DepAttentionDataset:
    dataset = DepAttentionRawDataset(fp=fp,
                                     tokenizer=tokenizer,
                                     max_length=max_length)
    dataset.load_dataset()
    return DepAttentionDataset(dataset=dataset, train_prompt=train_prompt)


if __name__ == '__main__':

    ################################################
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
