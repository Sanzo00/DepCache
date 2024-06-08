import argparse
from database.milvus import MilvusDB
from utils.llm_env import OllamaEnv
from database.neo4jdb import Neo4jVectorDB

from llama_index.core import (
    VectorStoreIndex, )

import os
import json
from llama_index.core import (
    Document,
    #   get_response_synthesizer
)


def get_rgb_docs(data_file):
    instances = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    text_list = []
    for instance in instances:
        text_list += instance['positive']
        text_list += instance['negative']

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(' ')) for x in text_list])
    print(
        f'text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}'
    )

    # build document for llamaindex
    rgb_docs = [Document(text=t) for t in text_list]
    return rgb_docs


def process_milvus_data(docs, db_name):
    milvus_db = MilvusDB(db_name, 1024, overwrite=False, store=True)

    storage_context = milvus_db.get_storage_context()

    VectorStoreIndex.from_documents(
        documents=docs,
        show_progress=True,
        storage_context=storage_context,
    )


def process_neo4j_data(docs):
    vector_db = Neo4jVectorDB(embed_dim=1024)
    vector_db.count()
    vector_db.clear()
    vector_db.count()

    vector_db.insert_documents(docs)
    vector_db.count()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--db',
                        type=str,
                        required=True,
                        help='database name, e.g. test.')

    args = parser.parse_args()
    print(args)

    llm = OllamaEnv('llama3:8b',
                    'BAAI/bge-large-en-v1.5',
                    chunk_size=512,
                    chunk_overlap=20,
                    embed_batch_size=10,
                    device='cuda:3',
                    port=11435)

    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "rag-cache/data/rgb/en.json")
    db_name = args.db

    rgb_docs = get_rgb_docs(data_file=rgb_data_path)
    print(f'all_rgb_docs: {len(rgb_docs)}')

    # process_milvus_data(rgb_docs, db_name)
    process_neo4j_data(rgb_docs)
