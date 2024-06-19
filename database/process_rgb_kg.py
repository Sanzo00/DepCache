import argparse
from database.neo4jdb import Neo4jGraphDB
import os
import json

from database.insert_triples import parallel_insert, insert_triple

home_dir = os.path.expanduser("~")


def insert_rgb_triplets(db):

    input_file = os.path.join(
        home_dir, 'rag-cache/database/triplets/rgb_llama2_70b_triplets.json')

    with open(input_file, 'r', encoding='utf-8') as f:
        loaded_triples = json.load(f)
    # print(len(loaded_triples))

    n_proc = 2
    # print(f'insert {len(loaded_triples)} triplets in kelm_{name}')
    parallel_insert(triplets=loaded_triples, db_name=db, nproc=n_proc)


def insert_crag_task1_triplets(db):

    input_file = os.path.join(
        home_dir,
        'rag-cache/database/triplets/crag_task1_llama2_70b_triplets.json')

    with open(input_file, 'r', encoding='utf-8') as f:
        loaded_triples = json.load(f)
    # print(len(loaded_triples))

    n_proc = 2
    # print(f'insert {len(loaded_triples)} triplets in kelm_{name}')
    parallel_insert(triplets=loaded_triples, db_name=db, nproc=n_proc)


def insert_rgb_triplets_neo4j():
    graph_db = Neo4jGraphDB()
    graph_db.info()
    graph_db.clear()
    graph_db.info()

    input_file = os.path.join(
        home_dir, 'rag-cache/database/triplets/rgb_llama2_70b_triplets.json')

    with open(input_file, 'r', encoding='utf-8') as f:
        loaded_triples = json.load(f)
    insert_triple(0, triplets=loaded_triples, graph_db=graph_db, verbose=True)
    graph_db.info()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--db',
                        type=str,
                        required=True,
                        help='database name, e.g. test.')

    args = parser.parse_args()
    print(args)

    # insert_rgb_triplets(args.db)

    # python process_rgb_kg.py --db neo4j
    # insert_rgb_triplets_neo4j()
