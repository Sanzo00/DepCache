import logging
# import sys
import os
import time

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OpenAIEnv, OllamaEnv
# from utils.llm_env import OllamaEnv
# from utils.extract import extract_triplets

# from llama_index.core.utils import print_text
from llama_index.readers.wikipedia import WikipediaReader
# from llama_index.core.query_engine import RetrieverQueryEngine

# from llama_index.core.indices.query.schema import QueryBundle
# from llama_index.core.schema import NodeWithScore
# from llama_index.core.retrievers import (
#     BaseRetriever,
#     VectorIndexRetriever,
#     KGTableRetriever,
#     # KnowledgeGraphRAGRetriever,
# )
from llama_index.core import KnowledgeGraphIndex

# from typing import List
# from llama_index.core.response_synthesizers import ResponseMode

from llama_index.core import (
    Document,
    #   get_response_synthesizer
)

import json
import uuid

from llama_index.core import (
    VectorStoreIndex, )

import argparse


def get_wiki_docs(wiki_pages):
    loader = WikipediaReader()
    wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
    text_length = [len(wiki.text) for wiki in wiki_documents]
    text_ids = [wiki.id_ for wiki in wiki_documents]
    doc_ids = [wiki.doc_id for wiki in wiki_documents]
    logging.info(
        f'Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}'
    )
    return wiki_documents


def get_fix_uuid(base_name, number):
    namespace = uuid.UUID('00000000-0000-0000-0000-000000000000')
    name_list = [f'{base_name}_{i}' for i in range(number)]
    uuid_list = [uuid.uuid5(namespace, name) for name in name_list]
    return uuid_list


def process_kg_data(nebula_db, documents, start, end):
    process_time = -time.time()

    storage_context = nebula_db.get_storage_context()
    extract_fn = None

    triplets_per_chunk = 10
    space_name = nebula_db.get_space_name()
    edge_types = ['relationship']
    rel_prop_names = ['relationship']
    tags = ['entity']

    kg_index = KnowledgeGraphIndex.from_documents(
        documents,
        storage_context=storage_context,
        kg_triplet_extract_fn=extract_fn,
        max_triplets_per_chunk=triplets_per_chunk,
        space_name=space_name,
        edge_types=edge_types,
        rel_prop_names=rel_prop_names,
        tags=tags,
        include_embeddings=True,
        show_progress=True,
        start_idx=start,
        end_idx=end)

    process_time += time.time()
    print(f'processing kg data cost {process_time}')

    return kg_index


def process_vector_data(milvus_db, documents, start, end):
    process_time = -time.time()

    storage_context = milvus_db.get_storage_context()

    vector_index = VectorStoreIndex.from_documents(
        documents=documents,
        show_progress=True,
        storage_context=storage_context,
        start_idx=start,
        end_idx=end,
    )

    process_time += time.time()
    print(f'processing vector data cost {process_time}')
    return vector_index


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, required=True, help='start nodes')
    parser.add_argument('--end', type=int, required=True, help='end nodes')
    parser.add_argument('--data', type=str, required=True, help='vector or kg')
    parser.add_argument('--llm',
                        choices=[
                            'chatgpt', 'llama2:7b', 'llama2:13b', 'llama2:70b',
                            'vicuna:7b', 'vicuna:13b'
                        ],
                        type=str,
                        help='llm, e.g. (llama2:7b, llama2:13b...)',
                        required=True)

    args = parser.parse_args()

    print(args.llm)

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm)

    # database_name = 'test'
    # database_name = 'rgb-tmp'
    database_name = 'lpztest'

    nebula_space_name = database_name
    nebula_db = NebulaDB(nebula_space_name)
    # nebula_db.count_edges()
    nebula_db.info()

    # nebula_db.clear()

    # llm_env = OllamaEnv(embed_batch_size=25, device='cuda:0')
    # database_name = 'rgb_bge'

    milvus_collection_name = database_name
    milvus_dim = llm_env.dim
    milvus_db = MilvusDB(milvus_collection_name,
                         milvus_dim,
                         overwrite=False,
                         store=True)

    milvus_db.show_collections_stats()
    # milvus_db.clear()
    # milvus_db.show_collections_stats()

    # milvus_db.clear()
    # nebula_db.clear()
    # exit(0)

    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "./rag-cache/database/data/en.json")
    print(rgb_data_path)

    # read rgb data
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
    print(f'all_rgb_docs: {len(rgb_docs)}')

    if args.data == 'kg':
        process_kg_data(nebula_db, rgb_docs, args.start, args.end)
    elif args.data == 'vector':
        process_vector_data(milvus_db, rgb_docs, args.start, args.end)
    else:
        raise NotImplementedError
