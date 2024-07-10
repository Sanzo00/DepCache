import os
import json
import argparse
from database.milvus import MilvusDB
from utils.llm_env import OllamaEnv
from database.neo4jdb import Neo4jVectorDB

from llama_index.core import (
    VectorStoreIndex,
    Document,
)
from data.rgb_info import get_rgb_docs


def process_milvus_data(docs, db_name):
    milvus_db = MilvusDB(db_name, 1024, overwrite=True, store=True)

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


def get_crag_task1_docs(data_file):
    instances = []
    with open(data_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            if 'search_results' in data:
                search_results = data['search_results']
                for result in search_results:
                    snippet = result.get('page_snippet', '')
                    if snippet:
                        instances.append(snippet)

    alpha_count = sum([len(x) for x in instances])
    word_count = sum([len(x.split(' ')) for x in instances])
    print(
        f'text_list: {len(instances)}, alpha: {alpha_count}, word_count: {word_count}'
    )

    # build document for llamaindex
    crag_task1_docs = [Document(text=t) for t in instances]
    return crag_task1_docs


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--db',
                        type=str,
                        required=True,
                        help='database name, e.g. test.')

    args = parser.parse_args()
    print(args)

    llm = OllamaEnv('llama2:7b',
                    'BAAI/bge-large-en-v1.5',
                    chunk_size=512,
                    chunk_overlap=20,
                    embed_batch_size=10,
                    device='cuda:0',
                    port=11434)

    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "rag-cache/data/rgb/en.json")
    rgb_data_path = os.path.join(home_dir,
                                 "/home/hdd/dataset/kg-data/rgb/en.json")

    db_name = args.db

    rgb_docs = get_rgb_docs(data_file=rgb_data_path)
    print(f'all_rgb_docs: {len(rgb_docs)}')

    process_milvus_data(rgb_docs, db_name)
    # process_neo4j_data(rgb_docs)
