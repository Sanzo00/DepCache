import json
import os
import random

import networkx as nx

from data.paths import KELM_DATAPATH
from utils.base import file_exist

name2num = {
    "10k": 10000,
    "100k": 100000,
    "500k": 500000,
    "1m": 1000000,
    "5m": 5000000,
    "10m": 10000000,
}


def kelm_filter_triplets(triplets):
    filter_triplets = []
    for triple in triplets:
        if any(len(x) == 0 for x in triple):
            continue

        if len(triple) != 3:
            assert len(triple) == 4
            # ['Cygnus CRS OA-6', 'Rocket launch', 'point in time', '23 March 2016']
            x, y, p, z = triple
            # filter_triplets.append([x, y, p])
            # filter_triplets.append([y, p, z])
            # filter_triplets.append([x, f'{p} {z}', y])
            filter_triplets.append((x, f"{p} {z}", y))

        else:
            filter_triplets.append(tuple(triple))

    print(f"before filter has {len(triplets)} triplets.")
    filter_triplets = list(set(filter_triplets))
    print(f"after filter the same triplet last {len(filter_triplets)} triplets.")
    return filter_triplets


def kelm_get_triplets(name="train"):
    # for name in ['train', 'validation', 'test']:
    json_file = os.path.join(KELM_DATAPATH, f"quadruples-{name}.json")
    if file_exist(json_file):
        triplets = kelm_load_triplets(json_file)
        return triplets

    data_file = os.path.join(KELM_DATAPATH, f"quadruples-{name}.tsv")
    assert file_exist(data_file)

    triplets = []
    with open(data_file, "r", encoding="utf-8") as file:
        for line in file:
            data = json.loads(line.strip())
            # sentence = data["sentence"]
            # serialized_triples = data["serialized_triples"]
            triplets += data["triples"]
    # print(f'parse {len(triplets)} triples from {data_file}.')

    triplets = kelm_filter_triplets(triplets)
    kelm_save_triplets(json_file, triplets)
    return triplets


def kelm_save_triplets(filename, all_triplets):
    with open(filename, "w", encoding="utf-8") as file:
        # todo(Sanzo): remove indent to compress filesize
        json.dump(all_triplets, file, ensure_ascii=False, indent=2)
        print(f"save {len(all_triplets)} triples to {filename}.")


def kelm_load_triplets(filename):
    with open(filename, "r", encoding="utf-8") as f:
        loaded_triples = json.load(f)

    loaded_triples = [tuple(triplet) for triplet in loaded_triples]
    # print(f'load {len(loaded_triples)} triples from {filename}.')

    return loaded_triples


def get_all_triplets():
    train_triplets = kelm_get_triplets(name="train")
    val_triplets = kelm_get_triplets(name="validation")
    test_triplets = kelm_get_triplets(name="test")
    triplets = train_triplets + val_triplets + test_triplets
    triplets = list(set(triplets))
    return triplets


def kelm_sample_triplets(num=-1):
    triplets = get_all_triplets()

    if num > len(triplets):
        num = len(triplets)
        print(f"num exceed the total triplets num, set num to {num}")
    if num == -1:
        return triplet

    random.seed(2000)
    random_triplets = random.sample(triplets, num)
    return random_triplets


def kelm_info():
    triplets = get_all_triplets()

    l_entities = [x for x, _, _ in triplets]
    r_entities = [x for _, _, x in triplets]
    entities = set(l_entities + r_entities)

    print(f"kelm has entities {len(entities)}, triplets {len(triplets)}")
    return entities, triplets


def kelm_load_graph(sample=None):
    triplets = get_all_triplets()

    # triplets = kelm_sample_triplets(num=10000)
    # src_dst = {}
    # for triplet in triplets:
    #     src,rel,dst = triplet
    #     if f'{src}#{dst}' not in src_dst:
    #         src_dst[f'{src}#{dst}'] = []
    #     src_dst[f'{src}#{dst}'].append(rel)

    # dup_cnt = 0
    # for key,values in src_dst.items():
    #     if len(values) > 1:
    #         print(f'#{key}#')
    #         print(f'#{values}#')
    #         print()
    #         dup_cnt += len(values)
    # print('dup_cnt', dup_cnt)

    l_entities = [x for x, _, _ in triplets]
    r_entities = [x for _, _, x in triplets]
    entities = set(l_entities + r_entities)
    print(f"kelm has entities {len(entities)}, triplets {len(triplets)}")

    G = nx.MultiDiGraph()

    for head, relation, tail in triplets:
        G.add_edge(head, tail, relationship=relation)

    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()

    print(f"node number: {num_nodes}, edge number: {num_edges}")

    ##################################
    # Son Heung-min#Hamburger SV#
    # ['member of sports team', 'end time 01 January 2013', 'start time 01 January 2010']#
    # src = 'Son Heung-min'
    # dst = 'Hamburger SV'
    # edges = G.get_edge_data(src, dst) # {id: {relationship: data}}
    # print('edge between {src} {dst})', edges)

    # edges = G.out_edges(src, data=True, keys=True) # (src, dst, id, {relationship: data})
    # print(f'all {src} edges', edges)
    ##################################

    if not sample:
        return G

    assert 0 < sample < 1

    degree_list = [(node, degree) for node, degree in G.degree()]
    degree_list_sorted = sorted(degree_list, key=lambda x: x[1], reverse=True)

    subgraph_edge_nums = int(num_edges * sample)

    sub_edges = []
    for node, deg in degree_list_sorted:
        if len(sub_edges) >= subgraph_edge_nums:
            break
        sub_edges += [
            [u, rel, v]
            for u, v, _, rels in G.out_edges(node, data=True, keys=True)
            for _, rel in rels.items()
        ]

        sub_edges += [
            [u, rel, v]
            for u, v, _, rels in G.in_edges(node, data=True, keys=True)
            for _, rel in rels.items()
        ]

        assert (
            len(G.out_edges(node, data=True, keys=True))
            + len(G.in_edges(node, data=True, keys=True))
            == deg
        )

        # print(len(sub_edges), len(G.out_edges(node, data=True, keys=True)), len(G.in_edges(node, data=True, keys=True)))

    subG = nx.MultiDiGraph()
    for head, relation, tail in sub_edges:
        subG.add_edge(head, tail, relationship=relation)

    num_nodes = subG.number_of_nodes()
    num_edges = subG.number_of_edges()
    print(f"node number: {num_nodes}, edge number: {num_edges}")


if __name__ == "__main__":

    # parse 10918092 triples from KELM-corpus/quadruples-train.tsv.
    # after filter the same triplet last 9347229 triplets.
    # save 9347229 triples to KELM-corpus/quadruples-train.json.

    # parse 1363788 triples from KELM-corpus/quadruples-validation.tsv.
    # after filter the same triplet last 1328784 triplets.
    # save 1328784 triples to KELM-corpus/quadruples-validation.json.

    # parse 1383003 triples from KELM-corpus/quadruples-test.tsv.
    # after filter the same triplet last 1346982 triplets.
    # save 1346982 triples to KELM-corpus/quadruples-test.json.

    from utils.timer import Timer

    timer = Timer(verbose=True)

    # kelm kg info: 4852662 entities, 11373439 triplets
    # with timer.timing('load kelm'):
    #     kelm_info()

    with timer.timing("convert networkx"):
        # kelm_load_graph()
        kelm_load_graph(sample=0.1)

    sample_triplets = kelm_sample_triplets(5)
    print(f"sample triplets {len(sample_triplets)}")

    for triplet in sample_triplets:
        print(triplet)
