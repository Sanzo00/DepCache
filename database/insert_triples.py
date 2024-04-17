import time
# import uuid
import argparse
from database.nebulagraph import NebulaDB
# from database.milvus import MilvusDB
# from utils.llm_env import OpenAIEnv, OllamaEnv
# from utils.extract import TripletExtractor

# from llama_index.readers.wikipedia import WikipediaReader
# from llama_index.core import (VectorStoreIndex, KnowledgeGraphIndex)

# import os
import json
# from llama_index.core import (
#     Document,
#     #   get_response_synthesizer
# )
import multiprocessing


def insert_triple(pid, triples, nebula_db: NebulaDB, verbose=False):
    start_time = time.time()
    for i, triplet in enumerate(triples):
        if i and i % 10000 == 0 and verbose:
            print(
                f'processor {pid} insert {i}/{len(triples)} triples to {nebula_space_name}, cost {time.time() - start_time : .3f}s.'
            )
        nebula_db.upsert_triplet(triplet)
    end_time = time.time()
    print(
        f'pid {pid} insert {len(triples)} triples cost {end_time - start_time : .3f}s.'
    )


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    # parser.add_argument('--data',
    #                     type=str,
    #                     required=True,
    #                     choices=['kg', 'vector', 'all'],
    #                     help='vector or kg')
    parser.add_argument('--db',
                        type=str,
                        required=True,
                        help='database name, e.g. test.')
    parser.add_argument(
        '--proc',
        type=int,
        # required=True,
        default=10,
        help='processor numbers, e.g. test.')
    parser.add_argument('--extract',
                        choices=[
                            'rebel',
                            'llm',
                        ],
                        type=str,
                        default='llm',
                        help='extract model, e.g. llm, rebel')

    args = parser.parse_args()
    print(args)

    # logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    nebula_space_name = args.db
    nebula_db = NebulaDB(nebula_space_name)
    nebula_db.count_edges()
    nebula_db.info()

    # 创建多个进程
    processes = []
    proc = args.proc

    # filename = f'./kelm_1m_triplets.txt.json'
    # with open(filename, 'r', encoding='utf-8') as f:
    #     kelm_triples = json.load(f)

    # filename = f'/home/yuanh/rag-cache/database/rgb_llama2_70b_triplets.txt.json'
    # with open(filename, 'r', encoding='utf-8') as f:
    #     rgb_triples = json.load(f)

    # for triplet in rgb_triples:
    #     print(triplet)

    # triple_set = set()
    # cnt = 0
    # for triplet in rgb_triples:
    #     triplet = tuple(triplet)
    #     if triplet in triple_set:
    #         cnt += 1
    #         print(cnt, triplet)
    #     else:
    #         triple_set.add(triplet)

    # print(len(rgb_triples), len(kelm_triples))
    # kelm_triples = set(tuple(triple) for triple in kelm_triples)
    # rgb_triples = set(tuple(triple) for triple in rgb_triples)
    # print(len(rgb_triples), len(kelm_triples))
    # print(len(rgb_triples - kelm_triples))

    # cnt = 0
    # for i,x in enumerate(rgb_triples):
    #     x = tuple(x)
    #     if x not in kelm_triples:
    #         cnt += 1
    #         print(i, cnt, x)
    # exit(1)

    # for f_type in ['test']:1364256/1429187
    # for f_type in ['validation']:# 1338261/1402217   1337560/1402217
    # for f_type in ['train']:#
    # for f_type in ['train', 'validation', 'test']:
    # filename = f'/home/yuanh/rag-cache/database/rgb_llama2_70b_triplets.txt.json'
    # filename = f'/home/yuanh/rag-cache/data/KELM-corpus/quadruples-validation.txt'
    # filename = f'/home/yuanh/rag-cache/data/KELM-corpus/quadruples-test.txt'
    filename = '/home/yuanh/rag-cache/data/KELM-corpus/quadruples-train.txt'
    with open(filename, 'r', encoding='utf-8') as f:
        loaded_triples = json.load(f)

    for triple in loaded_triples:
        assert len(triple) == 3
        for x in triple:
            assert len(x) > 0
    print(f'load {len(loaded_triples)} triples from {filename}.')
    loaded_triples = loaded_triples[:7500000]

    # loaded_triples = loaded_triples[:1000000 - 80000]
    # print(f'will insert {len(loaded_triples)} triples.')

    start_time = time.time()
    # insert_triple(loaded_triples, nebula_db)

    step = (len(loaded_triples) + proc - 1) // proc
    for i in range(proc):
        start = i * step
        end = min(start + step, len(loaded_triples))
        print(f'pid {i} take {start}-{end}')

        p = multiprocessing.Process(target=insert_triple,
                                    args=(
                                        i,
                                        loaded_triples[start:end],
                                        nebula_db,
                                        True,
                                    ))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    # for i,triplet in enumerate(loaded_triples):
    #     if i and i % 10000 == 0:
    #         print(f'insert {i}/{len(loaded_triples)} triples to {nebula_space_name}, cost {time.time() - start_time : .3f}s.')
    #     nebula_db.upsert_triplet(triplet)

    end_time = time.time()

    print(
        f'insert {len(loaded_triples)} triples to {nebula_space_name}, cost {end_time - start_time : .3f}s.'
    )

    time.sleep(5)
    nebula_db.count_edges()
    nebula_db.info()
    print()

    # for _ in range(3):
    #     nebula_db.count_edges()
    #     nebula_db.info()
