import os
import json
import random


def parse_triple_from_kelm(filename):
    all_triples = []
    all_triples_num = 0

    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            data = json.loads(line.strip())

            sentence = data["sentence"]
            serialized_triples = data["serialized_triples"]
            triples = data["triples"]

            all_triples_num += len(triples)
            all_triples += triples

    assert all_triples_num == len(all_triples)
    print(f'parse {all_triples_num} triples from {input_file}.')

    return all_triples


def save_triple(filename, all_triples):

    with open(filename, 'w', encoding='utf-8') as file:
        filter_triples = []
        for triple in all_triples:
            # filter empty triple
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
                filter_triples.append([x, p, y])
                filter_triples.append([y, p, z])
            else:
                filter_triples.append(triple)
            # assert len(triple) == 3
            # triple_str = ','.join(triple)
            # file.write(triple_str + '\n')

        print(f'before filter has {len(filter_triples)} triplets.')
        filter_triples = set(tuple(triplet) for triplet in filter_triples)
        print(
            f'after filter the sample triplet last {len(filter_triples)} triplets.'
        )
        filter_triples = [list(triplet) for triplet in filter_triples]

        json.dump(filter_triples, file, ensure_ascii=False, indent=4)

        print(f'save {len(filter_triples)} triples to {output_file}.')


def load_triple(filename):

    # 加载JSON文件并解析为Python对象
    with open(filename, 'r', encoding='utf-8') as f:
        loaded_triples = json.load(f)

    print(f'load {len(loaded_triples)} triples from {output_file}.')

    # for triple in loaded_triples:
    #     for x in triple:
    #         if len(x) == 0:
    #             print(triple)
    # print(triple)

    random_triples = random.sample(loaded_triples, 10)
    print(filename)
    print([x for x, _, _ in random_triples])
    print()


if __name__ == '__main__':
    home_dir = os.path.expanduser('~')

    for f_type in ['train', 'validation', 'test']:
        input_file = os.path.join(
            home_dir, f'rag-cache/data/KELM-corpus/quadruples-{f_type}.tsv')
        output_file = os.path.join(
            home_dir, f'rag-cache/data/KELM-corpus/quadruples-{f_type}.txt')

        all_triples = parse_triple_from_kelm(input_file)
        save_triple(output_file, all_triples)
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
