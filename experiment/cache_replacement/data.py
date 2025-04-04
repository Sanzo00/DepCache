import argparse
import random
import re

from utils import read_json, save_to_json

random.seed(2000)


def two_hop_parse_triplets(query):
    # 定义正则表达式模式
    two_hop_pattern1 = re.compile(
        r"(.+) <-(?<! )(.+?)(?<! )- (.+) -(?<! )(.+?)(?<! )-> (.+)"
    )
    two_hop_pattern2 = re.compile(
        r"(.+) <-(?<! )(.+?)(?<! )- (.+) <-(?<! )(.+?)(?<! )- (.+)"
    )
    two_hop_pattern3 = re.compile(
        r"(.+) -(?<! )(.+?)(?<! )-> (.+) -(?<! )(.+?)(?<! )-> (.+)"
    )
    two_hop_pattern4 = re.compile(
        r"(.+) -(?<! )(.+?)(?<! )-> (.+) <-(?<! )(.+?)(?<! )- (.+)"
    )

    one_hop_pattern5 = re.compile(r"(.+) -(?<! )(.+?)(?<! )-> (.+)")
    one_hop_pattern6 = re.compile(r"(.+) <-(?<! )(.+?)(?<! )- (.+)")

    match = two_hop_pattern1.match(query)
    if match:
        entity1, relation1, entity2, relation2, entity3 = match.groups()
        return [(entity2, relation1, entity1), (entity2, relation2, entity3)]

    match = two_hop_pattern2.match(query)
    if match:
        entity1, relation1, entity2, relation2, entity3 = match.groups()
        return [(entity2, relation1, entity1), (entity3, relation2, entity2)]

    match = two_hop_pattern3.match(query)
    if match:
        entity1, relation1, entity2, relation2, entity3 = match.groups()
        return [(entity1, relation1, entity2), (entity2, relation2, entity3)]

    match = two_hop_pattern4.match(query)
    if match:
        entity1, relation1, entity2, relation2, entity3 = match.groups()
        return [(entity1, relation1, entity2), (entity3, relation2, entity2)]

    match = one_hop_pattern5.match(query)
    if match:
        entity1, relation1, entity2 = match.groups()
        return [(entity1, relation1, entity2)]

    match = one_hop_pattern6.match(query)
    if match:
        entity1, relation1, entity2 = match.groups()
        return [(entity2, relation1, entity1)]

    assert False, query


def kg_seqs_to_triplet_lists(kg_seqs):
    if not isinstance(kg_seqs, list):
        kg_seqs = [kg_seqs]
    return [two_hop_parse_triplets(rel) for rel in kg_seqs]


def get_key_value(triplet_list):
    assert len(triplet_list) <= 2

    path = triplet_list[0]
    key = f"{path[0]} -{path[1]}-> {path[2]}"

    if len(triplet_list) == 1:
        value = key
    else:
        path2 = triplet_list[1]
        value = f"{path[0]} -{path[1]}-> {path[2]} -{path2[1]}-> {path2[2]}"

    return key, value


def process_data(input_file, output_file, path_num=100, data_num=200):

    input_data = read_json(input_file)

    all_triplet_dict = {}

    for item in input_data:
        for subgraph in item["context"]:
            all_triplet_list = kg_seqs_to_triplet_lists(subgraph)

            for triplet_list in all_triplet_list:
                key, value = get_key_value(triplet_list)

                if key not in all_triplet_dict:
                    all_triplet_dict[key] = []

                all_triplet_dict[key].append(value)

    print(f"{len(all_triplet_dict)=}")

    all_path_len = [len(paths) for paths in all_triplet_dict.values() for path in paths]

    print(f"{min(all_path_len)=} {max(all_path_len)=}")

    output_data = []

    for hop1, paths in all_triplet_dict.items():
        if len(paths) < path_num:
            continue
        select_path = random.sample(paths, path_num)
        target_item = random.sample(input_data, 1)[0]

        # dict_keys(['id', 'context', 'context_str', 'question', 'answer', 'preamble', 'query', 'generated', 'label', 'prompt', 'accuracy'])

        # print(f"{target_item.keys()=}")

        output_data.append(
            {
                "id": target_item["id"],
                "context": [select_path],
                "question": target_item["question"],
                # "preamble": target_item["preamble"],
                # "query": target_item["query"],
            }
        )

    assert len(output_data) >= data_num, f"{len(output_data)=}, {data_num=}"
    output_data = random.sample(output_data, data_num)
    save_to_json(output_file, output_data)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Script to benchmark attention algorithm implementations."
    )
    parser.add_argument(
        "--path-num",
        type=int,
        default=300,
        help="Number of path",
    )

    parser.add_argument(
        "--data-num",
        type=int,
        default=200,
        help="Number of data",
    )

    args = parser.parse_args()

    path_num = args.path_num

    # input_file = "/home/yuanh/rag-cache/depattn/cache/rgb_ent10_pruning30.json"
    # output_file = f"/home/yuanh/rag-cache/depattn/cache/rgb_path{path}.json"
    # process_data(input_file, output_file, 100)

    # RGB
    # input_file = (
    #     "/home/yuanh/rag-cache/depattn/cache/rgb_refine_ent100_pruning500.json0-300"
    # )
    # output_file = f"/home/yuanh/rag-cache/depattn/cache/rgb_refine_path{path_num}_num{args.data_num}.json"

    # Multihop
    input_file = "/home/yuanh/rag-cache/depattn/cache/multihop_refine_ent100_pruning1000.json0-300"
    output_file = f"/home/yuanh/rag-cache/depattn/cache/multihop_refine_path{path_num}_num{args.data_num}.json"

    process_data(input_file, output_file, path_num, args.data_num)
