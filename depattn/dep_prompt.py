import torch
import networkx as nx
from typing import Dict, List, Tuple, Set, Optional, Literal, TypedDict  # noqa

from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
)
import numpy as np


# compute the ancestors nodes of each node
def dfs_find_ancestors(graph: nx.DiGraph, node: int,
                       ancestors_dict: Dict[int, Set[int]],
                       visited: Set[int]) -> None:

    if node in visited:
        return
    visited.add(node)

    # print(ancestors_dict)

    for parent in graph.predecessors(node):  # 获取当前节点的所有前驱（父节点）
        dfs_find_ancestors(graph, parent, ancestors_dict, visited)  # 递归向上搜索
        # 继承父节点的祖先
        ancestors_dict[node].update(ancestors_dict[parent])
        # print(node, ancestors_dict[node])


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

    @classmethod
    def build_from_edgelist(cls, edge_list: List[Tuple[int]]):
        trie = cls(idx=-1)
        trie.graph.remove_node(-1)
        for i, (u, v) in enumerate(edge_list):
            # trie.graph.add_node(self.idx, input_id=input_id)
            trie.graph.add_edge(u, v)
        trie.root = None
        return trie

    def remove_root(self):
        # print("remove", self.root)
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

    def dep_edge_dfs(self):

        if self.root:
            self.remove_root()
        # print(self.graph.nodes())
        ancestors_dict = {node: {node}
                          for node in self.graph.nodes()}  # 每个节点的初始祖先是自己
        visited = set()

        for node in self.graph.nodes():
            if node not in visited:
                dfs_find_ancestors(self.graph, node, ancestors_dict, visited)

        dep_edges = []
        for node, anc in ancestors_dict.items():
            dep_edges += [(node, v) for v in anc]

        return dep_edges

    # # 示例用法
    # G = nx.DiGraph()
    # edges = [(1, 2), (1, 3), (2, 4), (3, 4), (4, 5)]
    # G.add_edges_from(edges)

    # ancestors = get_all_ancestors(G)

    # # 打印每个节点的祖先集合
    # for node, anc in ancestors.items():
    #     print(f"Node {node}: Ancestors {sorted(anc)}")


class Node:
    id_counter = 0  # 共享的类变量，用于唯一递增 ID

    def __init__(self, text: str, tokenizer):
        self.text = text
        self.id = Node.id_counter
        Node.id_counter += 1

        self.num_tokens = None

        if isinstance(self.text, str):
            self.input_ids = tokenizer.encode(self.text,
                                              add_special_tokens=False)
        elif isinstance(self.text, list):
            assert isinstance(self.text[0], str)
            self.input_ids = [
                tokenizer.encode(text, add_special_tokens=False)
                for text in self.text
            ]
        else:
            raise NotImplementedError

    def compute_attention_mask(self):
        raise NotImplementedError("compute_attention_mask() 必须在子类中实现")

    def __repr__(self):
        return f"node_{self.id}, text={self.text[:10]}, input_ids={self.input_ids[:10]}"


class LinearNode(Node):

    def __init__(self, text: str, tokenizer):
        super().__init__(text, tokenizer)
        self.num_tokens = len(self.input_ids)

    def compute_attention_mask(self):
        attention_mask = torch.tril(torch.ones(
            (self.num_tokens, self.num_tokens), dtype=torch.bool),
                                    diagonal=0).cuda()
        return attention_mask


class TreeNode(Node):

    def __init__(self, text: str, tokenizer):
        super().__init__(text, tokenizer)

        assert isinstance(self.input_ids, list)
        self.trie = Trie.build(self.input_ids)
        self.num_tokens = len(self.trie.dfs_order())

    def compute_attention_mask(self):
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
        return attention_mask.cuda()


class DepPrompt:

    def __init__(self, tokenizer, system: str, context: list[str], query: str):

        self.system = LinearNode(system, tokenizer=tokenizer)  # system node
        self.context = [TreeNode(ctx, tokenizer=tokenizer)
                        for ctx in context]  # context nodes
        self.query = LinearNode(query, tokenizer=tokenizer)  # query node

        # Add all nodes to the id2node dictionary
        self.id2node: Dict[int, Node] = {self.system.id: self.system}

        self.id2node.update({node.id: node for node in self.context})
        self.id2node[self.query.id] = self.query

        self.dag = nx.DiGraph()  # 依赖 DAG（有向无环图）

        # construct dependency between different prompt part
        self.construct()

        # since query dependency all other nodes, so use topo sort
        self.prompt_order = list(nx.lexicographical_topological_sort(self.dag))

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

    def compute_attention_mask(self):

        def generate_attention_mask(attention_mask):
            attention_mask = attention_mask.to(dtype=torch.bfloat16)
            attention_mask = 1.0 - attention_mask
            attention_mask = attention_mask.masked_fill_(
                mask=attention_mask.to(dtype=torch.bool),
                value=torch.finfo(torch.bfloat16).min)
            return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)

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
        attention_mask = generate_attention_mask(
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
