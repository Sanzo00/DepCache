import torch
import networkx as nx
from typing import Dict, List, Tuple, Set, Optional, Literal, TypedDict  # noqa

from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
)
import numpy as np
from depattn.trie import Trie

from depattn.graph_utils import dfs_find_ancestors


class Node:
    id_counter = 0  # 共享的类变量，用于唯一递增 ID

    def __init__(self, text: str, tokenizer):
        self.text = text
        self.id = Node.id_counter
        Node.id_counter += 1

        self.num_tokens = None
        self.origin_input_ids = None  # origin input ids for input text
        self.input_ids = None  # sepcifial for Trie Node, trie input ids

        if isinstance(self.text, str):
            self.origin_input_ids = tokenizer.encode(self.text,
                                                     add_special_tokens=False)
            self.input_ids = self.origin_input_ids
        elif isinstance(self.text, list):
            assert isinstance(self.text[0], str)
            self.origin_input_ids = [
                tokenizer.encode(text, add_special_tokens=False)
                for text in self.text
            ]
        else:
            raise NotImplementedError

        self.attention_mask_inv = None
        self.attention_mask = None

    def compute_attention_mask(self):
        raise NotImplementedError("compute_attention_mask() 必须在子类中实现")

    def generate_attention_mask(self):
        if self.attention_mask is not None:
            return self.attention_mask
        attention_mask = self.compute_attention_mask()  # attention_mask_inv
        attention_mask = attention_mask.to(dtype=torch.bfloat16)
        self.attention_mask_inv = attention_mask

        attention_mask = 1.0 - attention_mask
        attention_mask = attention_mask.masked_fill_(
            mask=attention_mask.to(dtype=torch.bool),
            value=torch.finfo(torch.bfloat16).min)
        self.attention_mask = attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)
        return self.attention_mask

    def __repr__(self):
        return f"node_{self.id}, text={self.text[:10]}, input_ids={self.input_ids[:10]}"


class LinearNode(Node):

    def __init__(self, text: str, tokenizer):
        super().__init__(text, tokenizer)
        self.num_tokens = len(self.input_ids)

    def compute_attention_mask(self):
        if self.attention_mask_inv is not None:
            return self.attention_mask_inv
        self.attention_mask_inv = torch.tril(torch.ones(
            (self.num_tokens, self.num_tokens), dtype=torch.bool),
                                             diagonal=0).cuda()
        return self.attention_mask_inv


class TreeNode(Node):

    def __init__(self, text: str, tokenizer):
        super().__init__(text, tokenizer)
        assert isinstance(self.origin_input_ids, list)
        self.trie = Trie.build(self.origin_input_ids)
        self.num_tokens = len(self.trie.dfs_order())

        assert self.input_ids is None
        self.input_ids = self.trie.dfs_order_input_ids()
        # self.input_ids = self.trie.topo_order_input_ids()

    def compute_attention_mask(self):
        if self.attention_mask_inv is not None:
            return self.attention_mask_inv
        # dep_edge = self.trie.dep_edge()
        dep_edge = self.trie.dep_edge_dfs()
        node_order = self.trie.dfs_order()
        self.num_tokens = len(node_order)

        # 检查graph节点的合法性
        u_nodes = [u for u, _ in dep_edge]
        v_nodes = [v for _, v in dep_edge]
        assert min(u_nodes +
                   v_nodes) == 0 and max(u_nodes +
                                         v_nodes) == self.num_tokens - 1
        # 初始每个节点拥有与自己attention
        attention_mask = torch.eye(self.num_tokens, dtype=torch.bool)
        # 节点是按照dfs或topo进行排列，这里计算每个节点的下标，用于后面计算attention
        node_pos = {x: i for i, x in enumerate(node_order)}
        # dep_edge是graph的反向闭包
        for i, j in dep_edge:
            # 按照节点下标来将对应位置标记为1
            ii, jj = node_pos[i], node_pos[j]
            attention_mask[ii, jj] = 1

        assert attention_mask.sum().item() == len(dep_edge)
        self.attention_mask_inv = attention_mask.cuda()
        return self.attention_mask_inv


class DepPrompt:

    # TODO(sanzo): add answer parameter for training
    def __init__(self,
                 tokenizer,
                 system: str,
                 context: list[str],
                 query: str,
                 answer=None):

        self.system: LinearNode = LinearNode(
            system, tokenizer=tokenizer)  # system node
        self.context: List[TreeNode] = [
            TreeNode(ctx, tokenizer=tokenizer) for ctx in context
        ]  # context nodes
        self.query: LinearNode = LinearNode(query,
                                            tokenizer=tokenizer)  # query node

        # Add all nodes to the id2node dictionary
        self.id2node: Dict[int, Node] = {self.system.id: self.system}
        self.id2node.update({node.id: node for node in self.context})
        self.id2node[self.query.id] = self.query

        self.dag = nx.DiGraph()  # 依赖 DAG（有向无环图）

        # construct dependency between different prompt part
        self.construct()

        # since query dependency all other nodes, so use topo sort
        self.prompt_order: List[int] = list(
            nx.lexicographical_topological_sort(self.dag))
        self.prompt_order_nodes: List[Node] = self.get_prompt_order_nodes()

        # input_ids offset of each node
        self.token_offset = np.cumsum(
            [0] + [self.id2node[x].num_tokens
                   for x in self.prompt_order]).tolist()
        self.prompt_offset = {
            self.prompt_order[i]:
            (self.token_offset[i], self.token_offset[i + 1])
            for i in range(len(self.prompt_order))
        }

        # print(self.prompt_order)
        # print(self.prompt_offset)

    def get_prompt_order_nodes(self):
        return [self.id2node[id] for id in self.prompt_order]

    def construct(self):
        """构造 system、context、query 之间的依赖关系，并建立 DAG"""
        self.dag.add_node(self.system.id, label=f'system({self.system.id})')
        for i, ctx_node in enumerate(self.context):
            self.dag.add_node(ctx_node.id, label=f'context_{i}({ctx_node.id})')
        self.dag.add_node(self.query.id, label=f'query({self.query.id})')

        for ctx_node in self.context:
            self.dag.add_edge(self.system.id, ctx_node.id)  # system → context

        for ctx_node in self.context:
            self.dag.add_edge(ctx_node.id, self.query.id)  # context → query

    def generate_attention_mask(self, attention_mask):
        attention_mask = attention_mask.to(dtype=torch.bfloat16)
        attention_mask = 1.0 - attention_mask
        attention_mask = attention_mask.masked_fill_(
            mask=attention_mask.to(dtype=torch.bool),
            value=torch.finfo(torch.bfloat16).min)
        return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)

    def compute_attention_mask(self):
        # for compute mask between prompt part
        ancestors_dict = {node: {node} for node in self.dag}
        visited = set()

        for node in self.dag.nodes():
            if node not in visited:
                dfs_find_ancestors(self.dag, node, ancestors_dict, visited)

        mask_range_between_prompt = {}

        for u, vs in ancestors_dict.items():
            mask_range_between_prompt[u] = [
                self.prompt_offset[v] for v in vs if v != u
            ]
        print(f'{mask_range_between_prompt=}')

        # inter-prompt attention mask
        block_attention_mask = []
        for u in self.prompt_order:
            attention_mask_inv = self.id2node[u].compute_attention_mask()
            block_attention_mask.append(attention_mask_inv)
        attention_mask_inv = torch.block_diag(*block_attention_mask)

        # intra-prompt attention mask
        for u, rge in mask_range_between_prompt.items():
            row_idx = self.prompt_offset[u]
            for col_idx in rge:
                attention_mask_inv[row_idx[0]:row_idx[1],
                                   col_idx[0]:col_idx[1]] = True

        assert attention_mask_inv.shape[0] == self.token_offset[-1]
        attention_mask = self.generate_attention_mask(
            attention_mask=attention_mask_inv)

        # torch.set_printoptions(linewidth=500)
        # print(attention_mask_inv)

        return attention_mask

    def print_dag(self):
        dag_dict = nx.to_dict_of_lists(self.dag)
        for parent, children in dag_dict.items():
            children_labels = [
                self.dag.nodes[child]['label'] for child in children
            ]
            print(
                f"{self.dag.nodes[parent]['label']} → {', '.join(children_labels)}"
            )

    def print_nodes(self):
        for id, node in self.id2node.items():
            print(id, node)

    def __repr__(self):
        print("###########################")
        self.print_dag()
        info = f"DepPrompt(system={self.system}, context={self.context}, query={self.query})\n" \
               f"prompt_order = {self.prompt_order}\n"\
               f"prompt_offset = {self.prompt_offset}\n"\
               "###########################"
        #    f"ancestors_dict = {self.ancestors_dict}\n"\
        #    f"mask_range_between_prompt = {self.mask_range_between_prompt}\n"\

        return info


if __name__ == '__main__':

    model_name = "/home/hdd/model/Meta-Llama-3-8B-Instruct"

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False)

    # 示例使用
    system_text = "System prompt example"
    context_texts = [["job1 -> job2", 'job1 -> job3'],
                     ["surger1 -> surger2", 'surger1 -> surger3']]
    query_text = "Query example"

    dep_cache_prompt = DepPrompt(tokenizer, system_text, context_texts,
                                 query_text)

    print(dep_cache_prompt)
    dep_cache_prompt.compute_attention_mask()

    all_nodes = dep_cache_prompt.id2node

    for id, node in all_nodes.items():
        print('#####', id)
        print(node.compute_attention_mask())

    # print(dep_cache_prompt)
    # print(dep_cache_prompt.get_attention_masks())
