import logging
# import sys
import os
import time

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OpenAIEnv
# from utils.llm_env import OllamaEnv
# from utils.extract import extract_triplets

from llama_index.core.utils import print_text
from llama_index.readers.wikipedia import WikipediaReader
# from llama_index.core.query_engine import RetrieverQueryEngine

from llama_index.core.indices.query.schema import QueryBundle
from llama_index.core.schema import NodeWithScore
from llama_index.core.retrievers import (
    BaseRetriever,
    VectorIndexRetriever,
    KGTableRetriever,
    # KnowledgeGraphRAGRetriever,
)
from llama_index.core import KnowledgeGraphIndex

from typing import List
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


class CustomRetriever(BaseRetriever):
    """Custom retriever that performs both Vector search and Knowledge Graph search"""

    def __init__(self,
                 vector_retriever: VectorIndexRetriever,
                 kg_retriever: KGTableRetriever,
                 mode: str = "OR") -> None:
        """Init params."""

        self._vector_retriever = vector_retriever
        self._kg_retriever = kg_retriever
        if mode not in ("AND", "OR"):
            raise ValueError("Invalid mode.")
        self._mode = mode

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """Retrieve nodes given query."""

        vector_nodes = self._vector_retriever.retrieve(query_bundle)
        kg_nodes = self._kg_retriever.retrieve(query_bundle)

        vector_ids = {n.node.node_id for n in vector_nodes}
        kg_ids = {n.node.node_id for n in kg_nodes}

        combined_dict = {n.node.node_id: n for n in vector_nodes}
        combined_dict.update({n.node.node_id: n for n in kg_nodes})
        print(f'vector_ids: {len(vector_ids)}, kg_ids: {len(kg_ids)}')

        if self._mode == "AND":
            retrieve_ids = vector_ids.intersection(kg_ids)
        else:
            retrieve_ids = vector_ids.union(kg_ids)
        print(f'retrieve_ids: {len(retrieve_ids)}')

        ret_ids = retrieve_ids

        # ret_vec_ids  = [n.node.node_id for n in vector_nodes if n.node.node_id in retrieve_ids]
        # ret_kg_ids  = [n.node.node_id for n in kg_nodes if n.node.node_id in retrieve_ids]

        # ret_ids = ret_vec_ids + ret_kg_ids

        for id in ret_ids:
            print(id)

        retrieve_nodes = [combined_dict[rid] for rid in ret_ids]
        return retrieve_nodes


def checkanswer(prediction, ground_truth, verbose=False):

    prediction = prediction.lower()
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        if isinstance(instance, list):
            flag = False
            instance = [i.lower() for i in instance]
            for i in instance:
                if i in prediction:
                    flag = True
                    break
        else:
            instance = instance.lower()
            if instance not in prediction:
                flag = False
        labels.append(int(flag))

    if verbose:
        print_text(
            f'\nprediction: {prediction}, \nground_truth: {ground_truth}, \nlabels: {labels}\n',
            color='yellow')

    return labels


def multi_rag_query(llm_env,
                    questions,
                    query_engines,
                    engine_names,
                    verbose=False):

    if not isinstance(questions, list):
        questions = [questions]

    if not isinstance(query_engines, list):
        query_engines = [query_engines]

    if not isinstance(engine_names, list):
        engine_names = [engine_names]

    assert len(query_engines) == len(
        engine_names), "the number of query_engine and engine_name must equal!"

    query_answer = []
    for question in questions:
        answer_list = []
        for engine, name in zip(query_engines, engine_names):
            llm_env.clear_token_counter()
            answer = engine.query(question)
            llm_env.print_token_info()
            answer_list.append(answer.response)

            if verbose:
                print_text(f'\nquestion: {question} ({name})\n',
                           color='yellow')
                print_text(f'response: {answer}', color='yellow')
                print()
        query_answer.append(answer_list)
    return query_answer


def rag_query(llm_env, question, query_engine, engine_name, verbose=False):

    if verbose:
        llm_env.clear_token_counter()

    answer = query_engine.query(question)

    if verbose:
        llm_env.print_token_info()

    if verbose:
        print_text(f'\nquestion: {question} ({engine_name})\n', color='yellow')
        print_text(f'response: {answer}', color='yellow')
        print()

    return answer.response


def get_accuracy(results):
    tt = 0
    for i in results:
        label = i['label']
        if 0 not in label and 1 in label:
            tt += 1
    return tt / len(results)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, required=True, help='start nodes')
    parser.add_argument('--end', type=int, required=True, help='end nodes')
    parser.add_argument('--data', type=str, required=True, help='vector or kg')

    args = parser.parse_args()

    llm_env = OpenAIEnv()

    # database_name = 'test'
    database_name = 'rgb-tmp'

    nebula_space_name = database_name
    nebula_db = NebulaDB(nebula_space_name)
    # nebula_db.count_edges()
    # nebula_db.info()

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
