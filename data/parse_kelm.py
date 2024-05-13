import os
import json
import random
from utils.utils import create_dir

home_dir = os.path.expanduser('~')
name2num = {
    '10k': 10000,
    '100k': 100000,
    '500k': 500000,
    '1m': 1000000,
    '5m': 5000000,
    '10m': 10000000,
}


def parse_triple_from_kelm(filename):
    all_triplets = []
    all_triplets_num = 0

    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            data = json.loads(line.strip())

            # sentence = data["sentence"]
            # serialized_triples = data["serialized_triples"]
            triples = data["triples"]

            all_triplets_num += len(triples)
            all_triplets += triples

    assert all_triplets_num == len(all_triplets)
    print(f'parse {all_triplets_num} triples from {filename}.')

    return all_triplets


def filter_triplets(triplets):
    filter_triplets = []
    for triple in triplets:
        empty = False
        for x in triple:
            if len(x) == 0:
                empty = True
        if empty:
            continue

        if len(triple) != 3:
            assert len(triple) == 4
            # ['Cygnus CRS OA-6', 'Rocket launch', 'point in time', '23 March 2016']
            x, y, p, z = triple
            filter_triplets.append([x, p, y])
            filter_triplets.append([y, p, z])
        else:
            filter_triplets.append(triple)
        # assert len(triple) == 3
        # triple_str = ','.join(triple)
        # file.write(triple_str + '\n')

    print(f'before filter has {len(filter_triplets)} triplets.')
    filter_triplets = set(tuple(triplet) for triplet in filter_triplets)
    print(
        f'after filter the sample triplet last {len(filter_triplets)} triplets.'
    )
    filter_triplets = [list(triplet) for triplet in filter_triplets]
    return filter_triplets


def save_triple(filename, all_triplets):
    with open(filename, 'w', encoding='utf-8') as file:
        json.dump(all_triplets, file, ensure_ascii=False, indent=4)
        print(f'save {len(all_triplets)} triples to {filename}.')


def load_triple(filename):

    # 加载JSON文件并解析为Python对象
    with open(filename, 'r', encoding='utf-8') as f:
        loaded_triples = json.load(f)

    print(f'load {len(loaded_triples)} triples from {filename}.')

    # for triple in loaded_triples:
    #     for x in triple:
    #         if len(x) == 0:
    #             print(triple)
    # print(triple)

    random_triples = random.sample(loaded_triples, 10)
    print(filename)
    print([x for x, _, _ in random_triples])
    print()

    return loaded_triples


def parse_kelm():
    for f_type in ['train', 'validation', 'test']:
        input_file = os.path.join(
            home_dir, f'rag-cache/data/KELM-corpus/quadruples-{f_type}.tsv')
        output_file = os.path.join(
            home_dir, f'rag-cache/data/KELM-corpus/quadruples-{f_type}.json')

        all_triplets = parse_triple_from_kelm(input_file)
        all_triplets = filter_triplets(all_triplets)
        save_triple(output_file, all_triplets)
        load_triple(output_file)

    # parse 10918092 triples from ./KELM-corpus/quadruples-train.tsv.
    # save 11226182 triples to ./KELM-corpus/quadruples-train.txt.
    # load 11226182 triples from ./KELM-corpus/quadruples-train.txt.
    # parse 1363788 triples from ./KELM-corpus/quadruples-validation.tsv.
    # save 1402217 triples to ./KELM-corpus/quadruples-validation.txt.
    # load 1402217 triples from ./KELM-corpus/quadruples-validation.txt.
    # parse 1383003 triples from ./KELM-corpus/quadruples-test.tsv.
    # save 1429187 triples to ./KELM-corpus/quadruples-test.txt.
    # load 1429187 triples from ./KELM-corpus/quadruples-test.txt.


def split_kelm(names):
    # f_type = 'test'
    train_file = os.path.join(
        home_dir, 'rag-cache/data/KELM-corpus/quadruples-train.json')
    train_triplets = load_triple(train_file)

    test_file = os.path.join(
        home_dir, 'rag-cache/data/KELM-corpus/quadruples-test.json')
    test_triplets = load_triple(test_file)

    triplets = train_triplets + test_triplets
    triplets = filter_triplets(triplets)

    print(type(triplets))
    print(len(triplets))

    split_dir = os.path.join(home_dir, 'rag-cache/data/kelm-split/')
    create_dir(split_dir)

    n_triplets = len(triplets)
    for name in names:
        idx = name2num[name]
        if idx > n_triplets:
            break

        output_file = os.path.join(split_dir, f'train_test-{idx}.json')
        save_triple(output_file, triplets[:min(n_triplets, idx)])


if __name__ == '__main__':

    # parse_kelm()
    names = ['100k', '500k', '1m', '5m', '10m']
    split_kelm(names)
