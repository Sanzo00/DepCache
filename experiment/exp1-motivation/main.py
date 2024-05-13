import os
import time
from database.insert_triples import parallel_insert
import json
# import random
from database.nebulagraph import NebulaDB
import numpy as np
from data.parse_kelm import split_kelm

home_dir = os.path.expanduser('~')

name2num = {
    '10k': 10000,
    '100k': 100000,
    '500k': 500000,
    '1m': 1000000,
    '5m': 5000000,
    '10m': 10000000,
}


def run_command(cmd):
    print(cmd)
    os.system(cmd)


def nebula_db_cmd(mode='info', names=['100k', '1m', '10m']):
    # for name in ['1k', '10k', '100k', '1m', '10m']:
    for name in names:
        if mode == 'info':
            cmd = f'python ~/rag-cache/database/db-tool.py --dim 1024 --db kelm_{name} --info kg'
        elif mode == 'create':
            cmd = f'python ~/rag-cache/database/db-tool.py --dim 1024 --db kelm_{name} --create kg'
        else:
            raise NotImplementedError

        run_command(cmd)
        # time.sleep(5)


def insert_rgb_triplets(names):

    input_file = os.path.join(
        home_dir, 'rag-cache/database/triplets/rgb_llama2_70b_triplets.json')

    with open(input_file, 'r', encoding='utf-8') as f:
        loaded_triples = json.load(f)
    # print(len(loaded_triples))

    for name in names:
        num = name2num[name]
        assert num >= len(loaded_triples)

        n_proc = 2
        # print(f'insert {len(loaded_triples)} triplets in kelm_{name}')
        parallel_insert(triplets=loaded_triples,
                        db_name=f'kelm_{name}',
                        nproc=n_proc)

    # if insert sucks, continue manually...
    # if idx == 10000000:
    #   # loaded_triples = loaded_triples[995632:]
    #   # loaded_triples = loaded_triples[9973522:]
    #   # loaded_triples = loaded_triples[9999743:]
    #   # loaded_triples = loaded_triples[9999996:]


def insert_kelm_triplets(names):
    split_dir = os.path.join(home_dir, 'rag-cache/data/kelm-split/')

    # for idx, name in zip([1000, 10000, 100000, 1000000, 10000000], ['1k', '10k', '100k', '1m', '10m']):
    for name in names:
        idx = name2num[name]
        if idx <= 80902:
            continue
        # if idx in [1000, 10000, 100000, 1000000]:
        #   continue

        input_file = os.path.join(split_dir, f'train_test-{idx}.json')
        with open(input_file, 'r', encoding='utf-8') as f:
            loaded_triples = json.load(f)

        # loaded_triples = loaded_triples[80902:]
        # if insert sucks, continue manually...

        if idx == 500000:
            loaded_triples = loaded_triples[496956:]
        elif idx == 1000000:
            loaded_triples = loaded_triples[998940:]
        elif idx == 5000000:
            loaded_triples = loaded_triples[4992981:]
        elif idx == 10000000:
            loaded_triples = loaded_triples[9918867:]
        else:
            continue

        if len(loaded_triples) <= 0:
            continue

        # print(f'insert {len(loaded_triples)} triplets', name)
        # continue
        n_proc = min(10, max(5, len(loaded_triples) // 200000))
        # n_proc = max(5, len(loaded_triples) // 200000)
        parallel_insert(triplets=loaded_triples,
                        db_name=f'kelm_{name}',
                        nproc=n_proc)
        # parallel_insert(triplets=loaded_triples,
        #                 db_name=f'kelm_{name}',
        #                 nproc=3)


def query_time(
    db_name,
    nebula_db: NebulaDB,
    entities,
):
    all_time = []
    for entity in entities:
        if not isinstance(entity, list):
            entity = [entity]
        start_time = time.time()
        ret = nebula_db.get_rel_map(entities=entity, depth=2, limit=30)
        end_time = time.time()

        all_time.append(end_time - start_time)
        print(f'{entity} rel_map:', ret)
        # print(len(ret.keys()))
        print(f"{entity} cost {end_time-start_time:.3f}")

    print(f'\n############# db_name {db_name}')
    print('all query time: ', [f'{x:.2f}' for x in all_time])
    print('avg:', np.average(all_time))
    print('var:', np.var(all_time))
    print('sum:', np.sum(all_time))
    print()


def kg_query_exp(names, num=3):
    for i in range(num):
        for name in names:
            cmd = f'python baseline.py --db kelm_{name} --mode kg --log_path ./log/round{i}'
            run_command(cmd)


# def test_query_time():

#   split_dir = os.path.join(home_dir, 'rag-cache/data/kelm-split/')
#   for idx, name in zip([1000, 10000, 100000, 1000000, 10000000], ['1k', '10k', '100k', '1m', '10m']):
#     # if idx in [1000, 10000, 100000, 1000000]:
#     #   continue
#     if idx < 100000:
#       continue
#     input_file = os.path.join(split_dir, f'train_test-{idx}.json')
#     with open(input_file, 'r', encoding='utf-8') as f:
#       loaded_triples = json.load(f)

#     sub = [triplet[0] for triplet in loaded_triples]
#     obj = [triplet[1] for triplet in loaded_triples]
#     entities = list(set(sub + obj))

#     n_entities = len(entities)
#     # print(len(entities), len(sub), len(obj))
#     selected_entities = random.sample(entities, 20)
#     print(selected_entities)

#     db_name = f'kelm_{name}'
#     nebula_db = NebulaDB(db_name)
#     nebula_db.info()

#     query_time(db_name, nebula_db=nebula_db, entities=selected_entities)

#     selected_entities1 = random.sample(entities[:n_entities//2], 20)
#     selected_entities2 = random.sample(entities[n_entities//2:], 20)
#     double_entities = [[x,y] for x,y in zip(selected_entities1, selected_entities2)]

#     query_time(db_name, nebula_db=nebula_db, entities=double_entities)

if __name__ == '__main__':
    names = ['100k', '500k', '1m', '5m', '10m']
    split_kelm(names)
    nebula_db_cmd(mode='create', names=names)
    nebula_db_cmd(mode='info', names=names)
    insert_rgb_triplets(names)
    insert_kelm_triplets(names)
    kg_query_exp(names, 2)

    # test_query_time(names)
