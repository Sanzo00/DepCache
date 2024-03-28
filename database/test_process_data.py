import time
import uuid
import argparse
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OpenAIEnv, OllamaEnv
from utils.extract import extract_triplets

from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core import (VectorStoreIndex, KnowledgeGraphIndex)


def get_wiki_docs(wiki_pages, verbose=False):
    loader = WikipediaReader()
    wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
    text_length = [len(wiki.text) for wiki in wiki_documents]
    text_ids = [wiki.id_ for wiki in wiki_documents]
    doc_ids = [wiki.doc_id for wiki in wiki_documents]
    if verbose:
        print(
            f'Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}'
        )
    return wiki_documents


def get_fix_uuid(base_name, number):
    namespace = uuid.UUID('00000000-0000-0000-0000-000000000000')
    name_list = [f'{base_name}_{i}' for i in range(number)]
    uuid_list = [uuid.uuid5(namespace, name) for name in name_list]
    return uuid_list


def process_kg_data(nebula_db,
                    documents,
                    start,
                    end,
                    extract_fn=None,
                    triplets_per_chunk=10):
    process_time = -time.time()

    storage_context = nebula_db.get_storage_context()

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
    parser.add_argument('--db',
                        type=str,
                        required=True,
                        help='database name, e.g. test.')
    parser.add_argument('--llm',
                        choices=[
                            'chatgpt', 'llama2:7b', 'llama2:13b', 'vicuna:7b',
                            'vicuna:13b'
                        ],
                        type=str,
                        help='llm, e.g. openai,llama2:7b,',
                        required=True)

    args = parser.parse_args()

    print(args.llm)

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm)

    nebula_space_name = args.db
    nebula_db = NebulaDB(nebula_space_name)
    nebula_db.count_edges()
    nebula_db.info()

    milvus_collection_name = args.db
    milvus_dim = llm_env.dim
    milvus_db = MilvusDB(milvus_collection_name,
                         milvus_dim,
                         overwrite=False,
                         store=True)

    milvus_db.show_collections_stats()

    wiki_pages = ["LeBron_James"]

    docs = get_wiki_docs(wiki_pages, verbose=True)

    if args.data == 'kg' or args.data == 'all':
        process_kg_data(nebula_db,
                        docs,
                        args.start,
                        args.end,
                        extract_fn=extract_triplets,
                        triplets_per_chunk=10)
    elif args.data == 'vector' or args.data == 'all':
        process_vector_data(milvus_db, docs, args.start, args.end)
    else:
        raise NotImplementedError
