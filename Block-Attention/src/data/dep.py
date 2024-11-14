import gc
import json
import sys
from tqdm import tqdm
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from transformers import AutoTokenizer, PreTrainedTokenizer

from typing import Dict, List, Optional, Literal, TypedDict
from llama_index.core.utils import print_text

# @dataclass
# class SFTDataInstance:
#     prompt: str
#     answers: List[str]
#     generated: str
#     inputs:

SFTDataInstanceInputs = TypedDict("SFTDataInstanceInputs", {
    "input_ids": List[int],
    "labels": List[int]
})

SFTDataInstance = TypedDict("SFTDataInstance", {
    "prompt": str,
    "answers": List[str],
    "generated": str,
    "inputs": SFTDataInstanceInputs
})


def make_dep_attention_for_llama3(ins: SFTDataInstance, tokenizer: PreTrainedTokenizer) -> torch.Tensor:
    content = ins["prompt"] + ins["generated"]
    blocks: List[str] = [
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference documents that may help you in answering the user's question.\n\n"
    ]
    assert content.startswith(blocks[0]), blocks[0]
    content = content[len(blocks[0]):]

    pos = content.find("<|eot_id|>") + len("<|eot_id|>")
    documents = content[:pos]
    instruction_ans_response = content[pos:]

    pos = documents.find("\n- Title:")
    while pos != -1:
        doc = documents[:pos + 1]
        blocks.append(doc)
        documents = documents[pos + 1:]
        pos = documents.find("\n- Title:")
    assert documents.startswith("- Title:") and documents.endswith("<|eot_id|>"), documents
    blocks.append(documents[:-len("<|eot_id|>")])
    blocks.append("<|eot_id|>" + instruction_ans_response)

    assert blocks[-1].startswith(
        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "Please write a high-quantify answer for the given question using only the provided search documents"
    ), blocks[-1]
    blocks = [b for b in blocks if b != ""]

    block_input_ids = []
    block_num_tokens = []

    for b in blocks:
        ids = tokenizer.encode(b, add_special_tokens=False)
        block_input_ids.extend(ids)
        block_num_tokens.append(len(ids))

    block_input_ids = torch.tensor(data=block_input_ids, dtype=torch.int64)
    # truth_input_ids = torch.tensor(data=ins["inputs"]["input_ids"], dtype=torch.int64)
    # assert torch.all(input=torch.eq(input=block_input_ids, other=truth_input_ids,))

    total_tokens = block_input_ids.size(-1)
    attention_mask = torch.zeros(size=[total_tokens, total_tokens], dtype=torch.bool)
    helper_mask = torch.tril(input=torch.ones(size=[total_tokens, total_tokens], dtype=torch.bool), diagonal=0)

    offset = 0
    for num_tokens in block_num_tokens[:-1]:
        attention_mask[offset: offset + num_tokens, offset: offset + num_tokens] = helper_mask[:num_tokens, :num_tokens]
        offset += num_tokens
    num_tokens = block_num_tokens[-1]
    attention_mask[-num_tokens:] = helper_mask[total_tokens - num_tokens: total_tokens, :total_tokens]

    attention_mask = attention_mask.to(dtype=torch.bfloat16)
    attention_mask = 1.0 - attention_mask
    attention_mask = attention_mask.masked_fill_(
        mask=attention_mask.to(dtype=torch.bool), value=torch.finfo(torch.bfloat16).min
    )
    return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)





import networkx as nx
import torch
from typing import Union, List

class Trie:
    def __init__(self, idx=-1):
        self.graph = nx.DiGraph()
        self.root = 'root'
        self.node_idx = {'root':idx}
        self.idx = idx + 1
        self.graph.add_node(idx, input_id=idx)
        self.leaf = []

    def insert(self, input_ids: List[int]):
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

    def search(self, input_ids: torch.Tensor):
        current_node = self.root
        for idx in input_ids.tolist():
            next_node = f"{current_node}_{idx}"
            if not self.graph.has_node(next_node):
                return False
            current_node = next_node
        return self.graph.nodes[current_node].get("is_word", False)

    def starts_with(self, prefix: torch.Tensor):
        current_node = self.root
        for idx in prefix.tolist():
            next_node = f"{current_node}_{idx}"
            if not self.graph.has_node(next_node):
                return False
            current_node = next_node
        return True
    
    def get_max_value(self):
        max_value = None
        for node, data in self.graph.nodes(data=True):
            if "idx" in data:
                if max_value is None or data["idx"] > max_value:
                    max_value = data["idx"]
        assert max_value == self.idx
        return max_value, self.graph.number_of_nodes()
    
    def __len__(self):
        return self.graph.number_of_nodes() - 1


def trie_input_ids(input_ids_list: List[List[int]]) -> nx.DiGraph:
    trie = Trie(idx=-1)
    insert_edges_num = 0
    for input_ids in input_ids_list:
        insert_edges_num += len(input_ids)
        trie.insert(input_ids)
    print('insert trie', insert_edges_num, 'nodes')


    trie_graph = trie.graph
    trie_graph_node_num = trie_graph.number_of_nodes()
    trie_graph_edge_num = trie_graph.number_of_edges()

    trie_graph.remove_node(-1)
    assert trie_graph.number_of_nodes() == trie_graph_node_num - 1
    assert trie_graph.number_of_edges() == trie_graph_edge_num - 1

    # lex_topo_sorted_node_idxs = list(nx.lexicographical_topological_sort(digraph))
    lex_dfs_sorted_node_idxs = list(nx.dfs_preorder_nodes(trie_graph))
    print(lex_dfs_sorted_node_idxs)

    return trie_graph



class DepAttentionRawDataset:
    def __init__(self, fp: str, tokenizer: PreTrainedTokenizer, max_length: int):
        self.fp = fp
        self.tokenizer = tokenizer
        self.raw_dataset: List[SFTDataInstance] = []
        self.max_length = max_length

    def load_dataset(self):
        self.raw_dataset.clear()

        from utils import read_json
        data = read_json(self.fp)


        # with open(self.fp, "r", encoding="utf-8") as f:
        #     items: List[SFTDataInstance] = [json.loads(i) for i in f]

        items: List[SFTDataInstance] = []

        for item in data:
            # prompt = item['prompt']
            preamble = item['preamble']
            query = item['query']
            context = item['context']
            question = item['question']
            answer = item['answer']
            generated = item['generated']

            sys_input_ids = self.tokenizer.encode(preamble, add_special_tokens=False)

            # TODO(sanzo): use trie to construct the input_ids
            context_input_ids = [
                [self.tokenizer.encode(seq, add_special_tokens=False) for seq in subgraph] for subgraph in context
            ]

            context_dfs_input_ids = []


            for subgraph_input_ids in context_input_ids:
                print('subgraph', len(subgraph_input_ids))
                dfs_order_input_ids = trie_input_ids(subgraph_input_ids)
                print("trie nodes", len(dfs_order_input_ids))

                context_dfs_input_ids.extend(dfs_order_input_ids)

                sum_seq = 0
                for i, seq in enumerate(subgraph_input_ids):
                    print('seq', len(seq))
                    sum_seq += len(seq)
                print('sum_seq', sum_seq)
                print('dfs_order', len(context_dfs_input_ids))

            exit(0)


            # def trie_input_ids(input_ids_list: List[List[int]]) -> nx.DiGraph:
            #     trie = Trie(idx=-1)
            #     insert_edges_num = 0
            #     for input_ids in input_ids_list:
            #         insert_edges_num += len(input_ids)
            #         trie.insert(input_ids)
            #     print('insert trie', insert_edges_num, 'nodes')
            #     return trie


            q_input_ids = self.tokenizer.encode(query, add_special_tokens=False)
            g_input_ids = self.tokenizer.encode(generated, add_special_tokens=False)



            # input_ids = sys_input_ids + q_input_ids + g_input_ids
            # labels = [-100] * len(sys_input_ids + q_input_ids) + g_input_ids
            prompt_inupt_ids = sys_input_ids + context_dfs_input_ids + q_input_ids
            input_ids = prompt_inupt_ids + g_input_ids
            labels = [-100] * len(prompt_inupt_ids) + g_input_ids

            items.append(
                {
                    "prompt": "",
                    "answers": answer,
                    "generated": generated,
                    "inputs": {"input_ids": input_ids, "labels": labels}
                }
            )


        self.raw_dataset.extend([i for i in items if len(i['inputs']['input_ids']) < self.max_length])


class DepAttentionDataset(Dataset):
    def __init__(self, dataset: DepAttentionRawDataset, train_prompt: bool):
        super().__init__()
        self.dataset = dataset
        self.gc_counter = 0
        self.train_prompt = train_prompt

    def __len__(self) -> int:
        return len(self.dataset.raw_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        print_text(f"load data {idx}\n", color='green')
        self.gc_counter += 1
        if self.gc_counter % 256 == 0:
            torch.cuda.empty_cache()
            gc.collect()

        inputs: SFTDataInstanceInputs = self.dataset.raw_dataset[idx]['inputs']
        attention_mask = make_dep_attention_for_llama3(
            ins=self.dataset.raw_dataset[idx], tokenizer=self.dataset.tokenizer
        )
        return {
            "attention_mask": attention_mask,
            "input_ids": torch.tensor(data=[inputs["input_ids"]], dtype=torch.int64),
            "labels": torch.tensor(
                data=[inputs["labels"] if not self.train_prompt else inputs["input_ids"]], dtype=torch.int64
            )
        }


def get_dataset(fp: str, tokenizer: PreTrainedTokenizer, max_length: int,train_prompt: bool) -> DepAttentionDataset:
    dataset= DepAttentionRawDataset(fp=fp, tokenizer=tokenizer, max_length=max_length)
    dataset.load_dataset()
    return DepAttentionDataset(dataset=dataset, train_prompt=train_prompt)



