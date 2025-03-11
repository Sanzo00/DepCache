from typing import Dict, List, Literal, Optional, Set, Tuple, TypedDict  # noqa

import networkx as nx

from depattn.graph_utils import find_all_paths, find_ancestors


class Trie:

    def __init__(self, idx=-1):
        self.graph = nx.DiGraph()
        self.root = "root"
        self.node_idx = {"root": idx}
        self.idx = idx + 1
        self.graph.add_node(idx, input_id=idx)
        self.leaf = []
        self.dfs_order_cache = None
        self.topo_order_cache = None

        self.all_path_gid = None
        self.all_path_input_ids = None

    @classmethod
    def build(cls, input_ids_list: List[List[int]]):

        all_first_ids = [ids[0] for ids in input_ids_list]
        assert (
            len(set(all_first_ids)) == 1
        ), "All lists must have the same first element."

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
            assert (
                self.graph.number_of_edges() == old_edge_nums - 1
            ), f"old_edge_num {old_edge_nums}, new_edge_num {self.graph.number_of_edges()}"
            assert (
                self.graph.number_of_nodes() == old_node_nums - 1
            ), f"old_node_num {old_node_nums}, new_node_num {self.graph.number_of_nodes()}"
            self.root = None
        else:
            print("alrealdy remove the root node.")

    def insert(self, input_ids: List[int]):
        assert self.root, "root has been remove, please rebuild the trie!"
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

    def get_all_path_gid(self) -> List[Tuple[int]]:
        if self.all_path_gid is None:
            if self.root:
                self.remove_root()
            self.all_path_gid = find_all_paths(self.graph)
        return self.all_path_gid

    def get_all_path_input_ids(self) -> List[Tuple[int]]:
        if self.all_path_input_ids is None:
            all_path_gid = self.get_all_path_gid()
            all_path_input_ids = []
            for path in all_path_gid:
                input_ids = tuple([self.graph.nodes[x]["input_id"] for x in path])
                all_path_input_ids.append(input_ids)
            self.all_path_input_ids = all_path_input_ids

        return self.all_path_input_ids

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
                nx.lexicographical_topological_sort(self.graph)
            )
        return self.topo_order_cache

    def dfs_order_input_ids(self):
        dfs_nodes = self.dfs_order()
        dfs_input_ids = [self.graph.nodes[node_id]["input_id"] for node_id in dfs_nodes]
        return dfs_input_ids

    def topo_order_input_ids(self):
        topo_nodes = self.topo_order()
        topo_input_ids = [
            self.graph.nodes[node_id]["input_id"] for node_id in topo_nodes
        ]
        return topo_input_ids

    def dep_edge(self):
        if self.root:
            self.remove_root()
        reverse_subgraph = self.graph.reverse()
        topo_order = self.topo_order()
        ancestor_graph = nx.transitive_closure_dag(
            reverse_subgraph, topo_order=list(reversed(topo_order))
        )
        return [e for e in ancestor_graph.edges]

    def dep_edge_dfs(self):

        if self.root:
            self.remove_root()

        ancestors_dict = find_ancestors(self.graph)

        dep_edges = []
        for node, anc in ancestors_dict.items():
            dep_edges += [(node, v) for v in anc]

        return dep_edges
