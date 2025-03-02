from typing import Dict, List, Literal, Optional, Set, Tuple, TypedDict  # noqa

import networkx as nx


# compute the ancestors nodes of each node
def find_ancestors_helper(
    graph: nx.DiGraph, node: int, ancestors_dict: Dict[int, Set[int]], visited: Set[int]
) -> None:

    if node in visited:
        return
    visited.add(node)

    # print(ancestors_dict)

    for parent in graph.predecessors(node):
        find_ancestors_helper(graph, parent, ancestors_dict, visited)
        ancestors_dict[node].update(ancestors_dict[parent])
        # print(node, ancestors_dict[node])


def find_ancestors(graph: nx.DiGraph) -> Dict[int, Set[int]]:
    ancestors_dict = {node: {node} for node in graph}
    visited = set()
    for node in graph.nodes():
        if node not in visited:
            find_ancestors_helper(graph, node, ancestors_dict, visited)
    return ancestors_dict


def find_all_paths_helper(
    graph: nx.DiGraph, node: int, current_path: List[int], all_paths: List[List[int]]
) -> None:
    current_path.append(node)

    if graph.out_degree(node) == 0:
        # all_paths.append(list(current_path))
        all_paths.append(tuple(current_path))
    else:
        for child in graph.neighbors(node):
            find_all_paths_helper(graph, child, current_path, all_paths)

    current_path.pop()


def find_all_paths(graph: nx.DiGraph, root: int = 0) -> List[Tuple[int]]:
    all_paths = []
    find_all_paths_helper(graph, root, [], all_paths)
    return all_paths
