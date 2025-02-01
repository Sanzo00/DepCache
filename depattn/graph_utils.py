import networkx as nx
from typing import Dict, List, Tuple, Set, Optional, Literal, TypedDict  # noqa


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
