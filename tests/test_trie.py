import random
import time

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizer

from depattn.trie import Trie

# 全局 Tokenizer
MODEL_NAME = "/home/hdd/model/Meta-Llama-3-8B-Instruct"
tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=MODEL_NAME, use_fast=False
)

# 定义测试数据（省略部分）
SUBGRAPHS = {
    "subgraph1": [
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Is-> Defendant\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Accused-> Ftx\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Accused of-> Orchestrating financial fraud\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Facing-> Seven counts of criminal charges\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried <-Defense attorney of- Christian everdell\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Is-> A fraud\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Listened-> Assistant u.s. attorney\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Faces-> Seven federal charges\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Was-> Guilty\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Stole-> Billions of dollars\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Is-> A liar\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Directed-> Caroline ellison\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Was-> Calling the shots\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Shifted-> His gaze\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Did not discover-> What the account was for\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Discovered-> Fiat@ftx account\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Owned-> Alameda research\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Is-> Undesirable in political arenas\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Made decision-> Ultimately\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Has character flaw-> Arrogance\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Set up-> Ftx\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Put-> His head in his hands\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Is-> Former ceo of ftx\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Sat-> Almost motionless\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Donated to-> U.s. regulators and government officials\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Could face-> 115 years in jail\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried -Pleaded not guilty-> All counts\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried <-Spent time with- World politicians\n",
        "Founder of failed cryptocurrency exchange ftx <-Is- Sam bankman-fried <-Walked- Danielle sassoon\n",
    ],
    "subgraph2": [
        "Under investigation <-Are- Chelsea -Has-> General manager\n",
        "Under investigation <-Are- Chelsea -Prepared to-> Quadruple her salary\n",
        "Under investigation <-Are- Chelsea -Issued statement-> Nov. 4\n",
        "Under investigation <-Are- Chelsea -Has-> Team news\n",
        "Under investigation <-Are- Chelsea\n",
        "Under investigation <-Are- Chelsea -Have been-> Manic buyers\n",
        "Under investigation <-Are- Chelsea <-Played for- Kai havertz\n",
        "Under investigation <-Are- Chelsea -Surprise move-> Announcing departure\n",
        "Under investigation <-Are- Chelsea <-Sent off- Cristian romero\n",
        "Under investigation <-Are- Chelsea -Beat-> Championship blackburn\n",
        "Under investigation <-Are- Chelsea -Is-> Pl club\n",
        "Under investigation <-Are- Chelsea -Host-> Spurs\n",
        "Under investigation <-Are- Chelsea <-Vs- Tottenham\n",
        "Under investigation <-Are- Chelsea <-Played for- Jorginho\n",
        "Under investigation <-Are- Chelsea -Came from behind-> Afc wimbledon\n",
        "Under investigation <-Are- Chelsea -Have-> A rivalry\n",
        "Under investigation <-Are- Chelsea <-Vs- Man united\n",
        "Under investigation <-Are- Chelsea -Embarrassed-> United\n",
        "Under investigation <-Are- Chelsea -Face-> Brentford\n",
        "Under investigation <-Are- Chelsea -Beat-> Brighton & have albion\n",
        "Under investigation <-Are- Chelsea <-Scored a penalty- Cole palmer\n",
        "Under investigation <-Are- Chelsea <-Remains unavailable for- Ben chilwell\n",
        "Under investigation <-Are- Chelsea <-Levels for- Cole palmer\n",
        "Under investigation <-Are- Chelsea -Played-> Newcastle united\n",
        "Under investigation <-Are- Chelsea <-Plays- Middlesbrough\n",
        "Under investigation <-Are- Chelsea -Awarded penalty-> Tottenham\n",
        "Under investigation <-Are- Chelsea -Go into-> Match against gunners\n",
        "Under investigation <-Are- Chelsea -Is-> Drawn fixture\n",
        "Under investigation <-Are- Chelsea -Hollowing out-> Midfield\n",
        "Under investigation <-Are- Chelsea -Third goal-> Nicolas jackson\n",
    ],
}


def generate_edges(num_nodes, num_edges):
    edges = set()
    nodes = list(range(num_nodes))

    while len(edges) < num_edges:
        u, v = random.sample(nodes, 2)  # 选两个不同的节点
        if u < v:  # 保证方向，避免环
            edges.add((u, v))

    return list(edges)


def run_dep_edge_test(trie):
    """通用函数：测试 dep_edge 和 dep_edge_dfs 运行时间，并检查一致性"""
    # 计算 dep_edge() 运行时间
    start_time = time.perf_counter()
    dep_edges_1 = set(trie.dep_edge())
    nodes = trie.graph.nodes()
    dep_edges_1.update({(u, u) for u in nodes})
    time_dep_edge = time.perf_counter() - start_time

    # 计算 dep_edge_dfs() 运行时间
    start_time = time.perf_counter()
    dep_edges_2 = set(trie.dep_edge_dfs())
    time_dep_edge_dfs = time.perf_counter() - start_time

    # 结果一致性检查
    assert (
        dep_edges_1 == dep_edges_2
    ), "dep_edge() and dep_edge_dfs() results do not match."

    # 返回执行时间
    return time_dep_edge, time_dep_edge_dfs


@pytest.mark.parametrize(
    "num_nodes, num_edges",
    [
        (20, 30),  # small scale
        (200, 5000),  # medium scale
        (1000, 50000),  # medium scale
        # (10000, 500000),  # medium scale
    ],
)
def test_dep_edge_only_graph(num_nodes, num_edges):
    """测试 Trie 依赖边计算是否一致"""
    # 从edgelist中构建trie的graph
    start_time = time.perf_counter()
    edges = generate_edges(num_nodes, num_edges)
    end_time = time.perf_counter()
    print(f"\nGenerate edges cost {end_time - start_time:.6f} sec")
    # nodes = {u for edge in edges for u in edge}

    trie = Trie.build_from_edgelist(edges)

    # 运行测试
    time_dep_edge, time_dep_edge_dfs = run_dep_edge_test(trie)

    # 计算加速比
    speedup_ratio = (
        time_dep_edge_dfs / time_dep_edge if time_dep_edge > 0 else float("inf")
    )

    # 输出运行时间对比
    print(f"Test for {num_nodes} nodes and {num_edges} edges:")
    print(f"dep_edge() time:     {time_dep_edge:.6f} sec")
    print(f"dep_edge_dfs() time: {time_dep_edge_dfs:.6f} sec")
    print(f"Speedup ratio (DFS / transitive_closure): {speedup_ratio:.2f}\n")


@pytest.mark.parametrize("subgraph_key", SUBGRAPHS.keys())
def test_dep_edge(subgraph_key, capsys):
    """测试不同子图的 dep_edge 计算"""
    subgraph = SUBGRAPHS[subgraph_key]

    # 编码子图
    subgraph_input_ids = [
        tokenizer.encode(x, add_special_tokens=False) for x in subgraph
    ]

    # 构建 Trie
    trie = Trie.build(subgraph_input_ids)

    # 运行测试
    time_dep_edge, time_dep_edge_dfs = run_dep_edge_test(trie)

    # 计算加速比
    speedup_ratio = (
        time_dep_edge_dfs / time_dep_edge if time_dep_edge > 0 else float("inf")
    )

    # 输出结果
    print(f"\nTest for {subgraph_key}:")
    print(f"dep_edge() time:     {time_dep_edge:.6f} sec")
    print(f"dep_edge_dfs() time: {time_dep_edge_dfs:.6f} sec")
    print(f"Speedup ratio (DFS / transitive_closure): {speedup_ratio:.2f}\n")

    # 捕获并显示输出
    captured = capsys.readouterr()
    print(captured.out)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
