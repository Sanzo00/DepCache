from typing import Dict, List, Literal, Optional, Set, Tuple, TypedDict  # noqa

import networkx as nx
import numpy as np
import torch
from transformers import AutoTokenizer, PreTrainedTokenizer

from depattn.graph_utils import find_ancestors
from depattn.trie import Trie


def process_attention_mask(attention_mask_bool):
    attention_mask_bool = attention_mask_bool.to(dtype=torch.bfloat16)
    attention_mask_bool_inv = 1.0 - attention_mask_bool
    attention_mask = attention_mask_bool_inv.masked_fill_(
        mask=attention_mask_bool_inv.to(dtype=torch.bool),
        value=torch.finfo(torch.bfloat16).min,
    )
    return attention_mask.unsqueeze(dim=0).unsqueeze(dim=0)


class Node:
    id_counter = 0  # 共享的类变量，用于唯一递增 ID

    def __init__(self, text: str = None, tokenizer=None, input_ids: List[int] = None):

        self.text = text
        # self.tokenizer = tokenizer

        if input_ids is None:
            assert text is not None and tokenizer is not None

            if isinstance(self.text, str):
                self.origin_input_ids = tokenizer.encode(
                    self.text, add_special_tokens=False
                )
                self.input_ids = self.origin_input_ids
                self.num_tokens = len(self.input_ids)

            elif isinstance(self.text, list):
                assert isinstance(self.text[0], str)
                self.origin_input_ids = [
                    tokenizer.encode(text, add_special_tokens=False)
                    for text in self.text
                ]
                self.input_ids = None
                self.num_tokens = 0

            else:
                raise NotImplementedError
        else:
            self.origin_input_ids = input_ids  # origin input ids for input text
            self.input_ids = input_ids  # sepcifial for Trie Node, trie input ids
            self.num_tokens = len(self.input_ids)

        self.id = Node.id_counter
        Node.id_counter += 1

        self.attention_mask_bool = (
            None  # 0,1 attention mask, need replace the zero to -inf
        )
        self.attention_mask = None  # final attention mask, input to the LLM

        # compute prefix info for each node in dep_prompt
        # self.prefix_order = None

        # self.prefix_attention_mask = None
        # self.prefix_input_ids = None
        self.attention_mask_with_prefix = None
        self.input_ids_with_prefix = None

        # self.attention_mask_bool_with_prefix = None
        # self.attention_mask_with_prefix = None

    def compute_attention_mask_bool(self):
        raise NotImplementedError

    def compute_attention_mask_bool_with_prefix(self):
        raise NotImplementedError

    def compute_attention_mask(self):
        if self.attention_mask is not None:
            return self.attention_mask

        if self.attention_mask_bool is None:
            self.attention_mask_bool = self.compute_attention_mask_bool()

        self.attention_mask = process_attention_mask(self.attention_mask_bool)

        return self.attention_mask

    def format_print_string(self, x):
        if isinstance(x, str):
            return f"'{x[:5]}...'"  # 只打印前5个字符，并加上省略号
        elif isinstance(x, list) and all(isinstance(item, str) for item in x):
            truncated_list = [
                item[:5] + "..." if len(item) > 5 else item for item in x[:3]
            ]  # 处理前3个字符串
            return f"[{', '.join(truncated_list)}]... (total length: {len(x)})"  # 只显示前3个，输出总长度
        else:
            return "Unsupported type"  # 其他情况报错

    def __repr__(self):
        text_info = self.format_print_string(self.text)

        info = (
            f"###### node_{self.id}, {self.__class__.__name__}\n"
            f"text: {text_info}\n"
            f"input_ids: {self.input_ids[:10]}, total length: {len(self.input_ids)}\n"
        )

        if self.input_ids_with_prefix is not None:
            info += f"input_ids_with_prefix: {self.input_ids_with_prefix[:20]}, total length: {len(self.input_ids_with_prefix)}\n"

        if self.attention_mask_with_prefix is not None:
            info += (
                f"attention_mask_with_prefix: {self.attention_mask_with_prefix.shape}\n"
                f"{self.attention_mask_with_prefix}\n"
            )

        return info


class LinearNode(Node):

    def __init__(self, text: str = None, tokenizer=None, input_ids: List[int] = None):
        super().__init__(text=text, tokenizer=tokenizer, input_ids=input_ids)

    def compute_attention_mask_bool(self):
        if self.attention_mask_bool is not None:
            return self.attention_mask_bool
        self.attention_mask_bool = torch.tril(
            torch.ones((self.num_tokens, self.num_tokens), dtype=torch.bool), diagonal=0
        )
        return self.attention_mask_bool


class TreeNode(Node):

    def __init__(
        self, text: str = None, tokenizer=None, input_ids: List[List[int]] = None
    ):
        super().__init__(text=text, tokenizer=tokenizer, input_ids=input_ids)
        assert isinstance(self.origin_input_ids, list)
        self.trie = Trie.build(self.origin_input_ids)
        self.input_ids = self.trie.dfs_order_input_ids()
        # self.input_ids = self.trie.topo_order_input_ids()
        self.num_tokens = len(self.input_ids)

        self.path_input_ids_to_loc = None

        # self.init_(self.origin_input_ids)

    def init_(self, input_ids: List[List[int]]):
        super().__init__(input_ids=input_ids)
        assert isinstance(self.origin_input_ids, list)
        self.trie = Trie.build(input_ids)
        self.input_ids = self.trie.dfs_order_input_ids()
        # self.input_ids = self.trie.topo_order_input_ids()
        self.num_tokens = len(self.input_ids)

    def path_input_ids_to_kv_loc(self):
        if self.path_input_ids_to_loc is None:
            path_input_ids_to_loc = {}
            all_path = self.trie.get_all_path_gid()
            all_path_input_ids = self.trie.get_all_path_input_ids()
            for path, input_ids in zip(all_path, all_path_input_ids):
                path_input_ids_to_loc[input_ids] = path

            self.path_input_ids_to_loc = path_input_ids_to_loc
        return self.path_input_ids_to_loc

    def get_all_path_input_ids(self):
        return self.trie.get_all_path_input_ids()

    def compute_attention_mask_bool(self):
        if self.attention_mask_bool is not None:
            return self.attention_mask_bool
        # dep_edge = self.trie.dep_edge()
        # TODO(performance): speed up
        dep_edge = self.trie.dep_edge_dfs()
        node_order = self.trie.dfs_order()

        # 检查graph节点的合法性
        u_nodes = [u for u, _ in dep_edge]
        v_nodes = [v for _, v in dep_edge]
        assert (
            min(u_nodes + v_nodes) == 0
            and max(u_nodes + v_nodes) == self.num_tokens - 1
        )
        # 初始每个节点拥有与自己attention
        attention_mask_bool = torch.eye(self.num_tokens, dtype=torch.bool)
        # 节点是按照dfs或topo进行排列，这里计算每个节点的下标，用于后面计算attention
        node_pos = {x: i for i, x in enumerate(node_order)}

        for i, j in dep_edge:
            # 按照节点下标来将对应位置标记为1
            ii, jj = node_pos[i], node_pos[j]
            attention_mask_bool[ii, jj] = 1

        assert attention_mask_bool.sum().item() == len(dep_edge)
        self.attention_mask_bool = attention_mask_bool
        return self.attention_mask_bool


class DepPrompt:

    # TODO(sanzo): add answer parameter for training
    def __init__(
        self,
        tokenizer,
        system: str,
        context: List[List[str]],
        query: str,
        answer: str = None,
    ):

        self.system: LinearNode = LinearNode(system, tokenizer=tokenizer)  # system node
        self.context: List[TreeNode] = [
            TreeNode(ctx, tokenizer=tokenizer) for ctx in context
        ]  # context nodes
        self.query: LinearNode = LinearNode(query, tokenizer=tokenizer)  # query node

        # TODO(sanzo): hack way (ugly)
        if answer:
            self.answer: LinearNode = LinearNode(
                answer, tokenizer=tokenizer
            )  # answer node
        else:
            self.answer = None

        # Add all nodes to the id2node dictionary
        self.id2node: Dict[int, Node] = {self.system.id: self.system}
        self.id2node.update({node.id: node for node in self.context})
        self.id2node[self.query.id] = self.query

        # TODO(sanzo): hack way (ugly)
        if answer:
            self.id2node[self.answer.id] = self.answer

        self.dag = nx.DiGraph()  # 依赖 DAG（有向无环图）

        # construct dependency between different prompt part
        self.construct()

        # since query dependency all other nodes, so use topo sort
        self.prompt_order: List[int] = list(
            nx.lexicographical_topological_sort(self.dag)
        )
        self.prompt_order_nodes: List[Node] = self.get_prompt_order_nodes()

        # input_ids offset of each node
        self.token_offset = np.cumsum(
            [0] + [self.id2node[x].num_tokens for x in self.prompt_order]
        ).tolist()
        # self.prompt_offset = {
        #     self.prompt_order[i]: (self.token_offset[i], self.token_offset[i + 1])
        #     for i in range(len(self.prompt_order))
        # }
        self.prompt_offset = {
            key: (start, end)
            for key, start, end in zip(
                self.prompt_order, self.token_offset, self.token_offset[1:]
            )
        }

        self.ancestors: Dict[int, Set[int]] = find_ancestors(self.dag)
        # print(self.prompt_order)
        # print(self.prompt_offset)
        self.input_ids = self.get_input_ids()
        self.origin_input_ids = self.get_origin_input_ids()

        self.attention_mask = None
        self.attention_mask_bool = None
        self.input_ids_with_prefix = None

    def get_input_ids(self):
        input_ids = []
        for node in self.get_prompt_order_nodes():
            assert node.input_ids is not None
            input_ids += node.input_ids
        return input_ids

    # def get_input_ids_with_prefix(self):
    #     # get system and [context] prefix input ids
    #     if self.input_ids_with_prefix is not None:
    #         return self.input_ids_with_prefix
    #     node_ids = [self.system.id] + [x.id for x in self.context]
    #     self.input_ids_with_prefix = [
    #         self.id2node[x].input_ids_with_prefix for x in node_ids
    #     ]
    #     return self.input_ids_with_prefix

    # def compute_input_idx_with_prefix(self):
    #     for node_id in self.prompt_order:
    #         node = self.id2node[node_id]
    #         node_ancestors = list(self.ancestors[node_id])
    #         prefix_node_order = sorted(
    #             node_ancestors, key=lambda x: self.prompt_order.index(x)
    #         )
    #         # index_map = {val: idx for idx, val in enumerate(self.prompt_order)}

    #         input_ids_with_prefix = []
    #         for x in prefix_node_order:
    #             input_ids_with_prefix += self.id2node[x].input_ids
    #         node.input_ids_with_prefix = input_ids_with_prefix
    def get_origin_input_ids(self):
        origin_input_ids = []
        for node in self.get_prompt_order_nodes():
            assert node.origin_input_ids is not None
            if isinstance(node.origin_input_ids[0], list):
                origin_input_ids += sum(node.origin_input_ids, [])
            else:
                origin_input_ids += node.origin_input_ids
        return origin_input_ids

    def get_prompt_order_nodes(self):
        return [self.id2node[id] for id in self.prompt_order]

    def construct(self):
        """构造 system、context、query 之间的依赖关系，并建立 DAG"""
        self.dag.add_node(
            self.system.id, label=f"system({self.system.id})"
        )  # system node
        for i, ctx_node in enumerate(self.context):  # context nodes
            self.dag.add_node(ctx_node.id, label=f"context_{i}({ctx_node.id})")
        self.dag.add_node(self.query.id, label=f"query({self.query.id})")  # query node

        # TODO(sanzo): hack way (ugly)
        if self.answer:
            self.dag.add_node(
                self.answer.id, label=f"answer({self.answer.id})"
            )  # answer node

        for ctx_node in self.context:
            self.dag.add_edge(self.system.id, ctx_node.id)  # system → context

        for ctx_node in self.context:
            self.dag.add_edge(ctx_node.id, self.query.id)  # context → query

        # TODO(sanzo): hack way (ugly)
        if self.answer:
            self.dag.add_edge(self.query.id, self.answer.id)  # query → answer

    def get_last_token_length(self):  # query and answer length
        assert self.prompt_order[-2] == self.query.id
        if self.answer:
            assert self.prompt_order[-1] == self.answer.id
            return len(self.query.input_ids) + len(self.answer.input_ids)
        return len(self.query.input_ids)

    def get_answer_length(self):
        if self.answer:
            assert self.prompt_order[-1] == self.answer.id
            return len(self.answer.input_ids)
        return 0

    def compute_attention_mask_inner(self):
        # print("compute_attention_mask_inner")
        # intra-prompt attention mask
        block_attention_mask = []
        for u in self.prompt_order:
            attention_mask_bool = self.id2node[u].compute_attention_mask()
            block_attention_mask.append(attention_mask_bool)
        attention_mask_bool = torch.block_diag(*block_attention_mask)

        assert attention_mask_bool.shape[-2] == attention_mask_bool.shape[-1]
        assert attention_mask_bool.shape[-2] == len(self.input_ids)
        assert attention_mask_bool.shape[-2] == self.token_offset[-1]

        last_num_tokens = self.get_last_token_length()
        total_num_tokens = len(self.input_ids)
        attention_mask_bool[-last_num_tokens:, : total_num_tokens - last_num_tokens] = 1

        attention_mask = self.compute_attention_mask(attention_mask=attention_mask_bool)

        return attention_mask

    def compute_attention_mask(self):
        if self.attention_mask is not None:
            return self.attention_mask

        if self.attention_mask_bool is None:
            self.compute_attention_mask_bool()

        attention_mask = process_attention_mask(self.attention_mask_bool)
        assert attention_mask.shape[-2] == attention_mask.shape[-1]
        assert attention_mask.shape[-2] == len(self.input_ids)
        self.attention_mask = attention_mask

        return self.attention_mask

    def compute_attention_mask_bool(self):
        # Fix(sanzo): hack way only suit for (system, [context], query) the simple prompt dependency
        if self.attention_mask_bool is not None:
            return self.attention_mask_bool

        mask_range_between_prompt = {}

        for u, vs in self.ancestors.items():
            mask_range_between_prompt[u] = [self.prompt_offset[v] for v in vs if v != u]

        # intra-prompt attention mask
        block_attention_mask_bool = []
        for u in self.prompt_order:
            block_attention_mask_bool.append(
                self.id2node[u].compute_attention_mask_bool()
            )
        attention_mask_bool = torch.block_diag(*block_attention_mask_bool)

        # inter-prompt attention mask
        for u, rge in mask_range_between_prompt.items():
            row_idx = self.prompt_offset[u]
            for col_idx in rge:
                attention_mask_bool[
                    row_idx[0] : row_idx[1], col_idx[0] : col_idx[1]
                ] = True
        assert attention_mask_bool.shape[0] == self.token_offset[-1]
        self.attention_mask_bool = attention_mask_bool

        return self.attention_mask_bool

    def compute_attention_mask_with_prefix(self):
        root_node_id = self.system.id

        def dfs(graph: nx.DiGraph, node_id: int, pre_attention_mask_bool=None):

            # jumpy the query node
            if node_id == self.query.id:
                return

            node = self.id2node[node_id]

            node_attention_mask_bool = node.compute_attention_mask()

            if pre_attention_mask_bool is None:
                attention_mask_bool = node_attention_mask_bool
            else:
                block_attention_mask = [
                    pre_attention_mask_bool,
                    node_attention_mask_bool,
                ]
                attention_mask_bool = torch.block_diag(*block_attention_mask)

                pre_row_num = pre_attention_mask_bool.shape[-2]
                pre_col_num = pre_attention_mask_bool.shape[-2]
                curr_row_num = node_attention_mask_bool.shape[-2]
                curr_col_num = node_attention_mask_bool.shape[-2]
                assert curr_row_num == curr_col_num
                assert pre_row_num == pre_col_num
                assert (
                    curr_row_num + pre_col_num
                    == attention_mask_bool.shape[-1]
                    == attention_mask_bool.shape[-2]
                )

                attention_mask_bool[-curr_row_num:, :pre_row_num] = 1

            for child in graph.successors(node_id):
                dfs(graph, child, attention_mask_bool)

            torch.set_printoptions(linewidth=220)
            node.attention_mask_with_prefix = attention_mask_bool
            # node.attention_mask_with_prefix = self.compute_attention_mask(attention_mask=attention_mask_bool)

        dfs(self.dag, root_node_id)

        # Sanzo: only for inference, so answer is None
        assert self.answer is None
        self.query.attention_mask_with_prefix = self.compute_attention_mask()

    def pre_processing(self):
        # first compute ancestors of each node
        self.compute_prefix_input_idx()
        # Fix(sanzo): ref compute_refix input_idx and compute_attention_mask to compute the attention_mask_with_prefix
        self.compute_attention_mask_with_prefix()

    def print_dag(self):
        dag_dict = nx.to_dict_of_lists(self.dag)
        for parent, children in dag_dict.items():
            children_labels = [self.dag.nodes[child]["label"] for child in children]
            print(f"{self.dag.nodes[parent]['label']} → {', '.join(children_labels)}")

    def print_nodes(self):
        for id, node in self.id2node.items():
            print(id, node)

    def __repr__(self):
        print("###########################")
        for node in self.get_prompt_order_nodes():
            print(node)

        print("dag:")
        self.print_dag()

        print(f"prompt_order = {self.prompt_order}\n")
        print(f"prompt_offset = {self.prompt_offset}\n")
        print(
            f"input_ids = {self.input_ids[:5]}..., total length: {len(self.input_ids)}\n"
        )
        print("###########################")

        return ""


if __name__ == "__main__":

    model_name = "/home/hdd/model/Meta-Llama-3-8B-Instruct"

    tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name, use_fast=False
    )

    # 示例使用
    system_text = "System prompt example"
    context_texts = [
        ["job1 -> job2", "job1 -> job3"],
        ["surger1 -> surger2", "surger1 -> surger3"],
    ]
    query_text = "Query example"
    ans_text = "Answer example"

    dep_cache_prompt = DepPrompt(
        tokenizer, system_text, context_texts, query_text, answer=None
    )

    # dep_cache_prompt.pre_processing()
    # print(dep_cache_prompt)

    dep_cache_prompt.compute_attention_mask()

    all_nodes = dep_cache_prompt.id2node

    for id, node in all_nodes.items():
        print("#####", id)
        print(node.compute_attention_mask())

    print(dep_cache_prompt.get_input_ids())

    # print(dep_cache_prompt)
    # print(dep_cache_prompt.get_attention_masks())
