import sys

import networkx as nx
import pytest
import torch
from transformers import AutoTokenizer, PreTrainedTokenizer

from depattn.dep_prompt import LinearNode, TreeNode
from depattn.graph_utils import find_all_paths, find_ancestors

# 全局 Tokenizer
MODEL_NAME = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=MODEL_NAME, use_fast=False
)


def test_node_creation():
    text = "Hello, Cloud!"
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    print(f"{input_ids=}")

    # Create LinearNode using text and tokenizer
    linear_node_from_text = LinearNode(text=text, tokenizer=tokenizer)

    # Create LinearNode using input_ids
    linear_node_from_input_ids = LinearNode(input_ids=input_ids)

    # Test if LinearNode instances are equal
    assert (
        linear_node_from_text.origin_input_ids
        == linear_node_from_input_ids.origin_input_ids
    )
    assert linear_node_from_text.input_ids == linear_node_from_input_ids.input_ids
    assert linear_node_from_text.num_tokens == linear_node_from_input_ids.num_tokens

    texts = ["Hello, Cloud!", "Hello, World!"]
    input_ids = [tokenizer.encode(text, add_special_tokens=False) for text in texts]
    print(f"{input_ids=}")

    # Create TreeNode using text and tokenizer
    tree_node_from_text = TreeNode(text=texts, tokenizer=tokenizer)

    # Create TreeNode using input_ids
    tree_node_from_input_ids = TreeNode(
        input_ids=input_ids
    )  # Here, a nested list is passed

    # Test if TreeNode instances are equal
    assert (
        tree_node_from_text.origin_input_ids
        == tree_node_from_input_ids.origin_input_ids
    )
    assert tree_node_from_text.input_ids == tree_node_from_input_ids.input_ids
    assert tree_node_from_text.num_tokens == tree_node_from_input_ids.num_tokens


def test_node_attention_mask_bool():
    # Test LinearNode with input_ids
    input_ids = [1, 2, 3, 4, 5, 6]
    linear_node = LinearNode(input_ids=input_ids)
    attention_mask_bool = linear_node.compute_attention_mask_bool()

    # Validate the attention mask for LinearNode (should be lower triangular matrix)
    token_num = len(input_ids)
    assert attention_mask_bool.shape == (
        token_num,
        token_num,
    )  # Must be square matrix of size 6
    target = torch.tril(torch.ones(token_num, token_num))

    assert torch.equal(target, attention_mask_bool)

    # Test TreeNode with input_ids (nested list)
    input_ids = [[10, 11, 12], [10, 11, 13]]
    tree_node = TreeNode(input_ids=input_ids)
    attention_mask_bool_tree = tree_node.compute_attention_mask_bool()
    assert attention_mask_bool_tree.shape == (4, 4)
    attention_mask_bool.sum() == 9
    assert torch.all(attention_mask_bool.triu(diagonal=1) == 0)
    assert attention_mask_bool_tree[3][2] == False

    # Test TreeNode with input_ids (nested list)
    input_ids = [[10, 11, 12, 13, 14], [10, 11, 12, 13, 15], [10, 11, 12, 16, 17]]
    tree_node = TreeNode(input_ids=input_ids)
    attention_mask_bool_tree = tree_node.compute_attention_mask_bool()
    assert attention_mask_bool_tree.shape == (8, 8)
    attention_mask_bool.sum() == 29
    assert torch.all(attention_mask_bool.triu(diagonal=1) == 0)
    assert attention_mask_bool_tree[5][4] == False
    assert torch.all(attention_mask_bool_tree[6:8, 3:6] == False)


def test_find_ancestors():
    G = nx.DiGraph()

    # Add nodes and edges
    G.add_edges_from([(1, 2), (1, 3), (2, 4), (3, 4)])

    # Run find_ancestors function
    ancestors = find_ancestors(G)

    # Print the results for debugging
    for node in ancestors:
        print(f"Node {node} ancestors: {ancestors[node]}")

    # Assertions for test validation
    assert ancestors[1] == {1}
    assert ancestors[2] == {1, 2}
    assert ancestors[3] == {1, 3}
    assert ancestors[4] == {1, 2, 3, 4}


def test_find_all_path():

    # test only find_all_paths
    G = nx.DiGraph()

    # Add nodes and edges
    G.add_edges_from([(0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (3, 6)])

    # Run find_ancestors function
    all_paths = find_all_paths(G, root=0)

    expected_paths = [
        (0, 1, 2, 4),
        (0, 1, 2, 5),
        (0, 1, 3, 6),
    ]

    for path in all_paths:
        assert path in expected_paths, f"Path {path} was not found in the paths list."

    # test from TreeNode

    input_ids = [[10, 11, 12, 14], [10, 11, 12, 15], [10, 11, 13, 16]]
    tree_node = TreeNode(input_ids=input_ids)

    all_paths = tree_node.trie.get_all_path_gid()

    expected_paths = [  # trie constcut id is contiguous
        (0, 1, 2, 3),
        (0, 1, 2, 4),
        (0, 1, 5, 6),
    ]

    # print(all_paths)

    for path in all_paths:
        assert path in expected_paths, f"Path {path} was not found in the paths list."

    all_path_input_ids = tree_node.trie.get_all_path_input_ids()

    expected_path_input_ids = [
        (10, 11, 12, 14),
        (10, 11, 12, 15),
        (10, 11, 13, 16),
    ]
    for input_ids in all_path_input_ids:
        assert (
            input_ids in expected_path_input_ids
        ), f"Path {path} was not found in the paths list."


if __name__ == "__main__":

    sys.exit(pytest.main([__file__]))
