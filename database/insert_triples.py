import time
import argparse
from database.nebulagraph import NebulaDB
import json
import multiprocessing

# import os
# import sys
# from utils.utils import create_dir
# home_dir = os.path.expanduser('~')

# if log:
#     log_dir = os.path.join(home_dir, 'rag-cache/experiment/exp1-motivation/log')
#     create_dir(log_dir)
#     log_file = os.path.join(log_dir, f'insert-{len(triplets)}-triplets-pid{pid}.log')

# create_dir('./log')
# savedStdout = sys.stdout  #保存标准输出流
# file = open(log_filename, 'w')
# sys.stdout = file  #标准输出重定向至文件

# if args.log_path:
#     file.close()
#     sys.stdout = savedStdout  #标准输出重定向至文件


def insert_triple(pid,
                  triplets,
                  nebula_db: NebulaDB,
                  verbose=False,
                  log=False):
    start_time = time.time()
    for i, triplet in enumerate(triplets):
        if i and i % 10000 == 0 and verbose:
            print(
                f'processor {pid} insert {i}/{len(triplets)} triplets, cost {time.time() - start_time : .3f}s.'
            )
        nebula_db.upsert_triplet(triplet)
    end_time = time.time()
    print(
        f'pid {pid} insert {len(triplets)} triplets cost {end_time - start_time : .3f}s.'
    )


def parallel_insert(triplets, db_name, nproc=5):
    start_time = time.time()
    processes = []
    n_triplets = len(triplets)
    if n_triplets < 100:
        nproc = 1
    step = (n_triplets + nproc - 1) // nproc

    print(n_triplets, db_name, nproc, step)
    print(f'\ninsert {n_triplets} triplets in {db_name}, nproc={nproc}')

    nebula_db = NebulaDB(db_name)

    for i in range(nproc):
        start = i * step
        end = min(start + step, n_triplets)
        print(f'pid {i} take {start}-{end}')
        p = multiprocessing.Process(target=insert_triple,
                                    args=(
                                        i,
                                        triplets[start:end],
                                        nebula_db,
                                        True,
                                    ))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()
    end_time = time.time()

    print(f'insert_triple_parallel cost {end_time - start_time:.3f}')


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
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

    nebula_space_name = args.db
    proc = args.proc

    filename = '/home/yuanh/rag-cache/data/KELM-corpus/quadruples-train.txt'
    with open(filename, 'r', encoding='utf-8') as f:
        loaded_triplets = json.load(f)

    for triple in loaded_triplets:
        assert len(triple) == 3
        for x in triple:
            assert len(x) > 0
    print(f'load {len(loaded_triplets)} triplets from {filename}.')
    loaded_triplets = loaded_triplets[:100]

    parallel_insert(loaded_triplets, nebula_space_name, proc)
