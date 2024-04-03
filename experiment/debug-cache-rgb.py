# import logging
# import sys
import os
import time

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OpenAIEnv
from utils.llm_env import OllamaEnv
# from utils.extract import extract_triplets

from llama_index.core.utils import print_text
# from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core.query_engine import RetrieverQueryEngine

from llama_index.core.indices.query.schema import QueryBundle
from llama_index.core.schema import NodeWithScore
from llama_index.core.retrievers import (
    BaseRetriever,
    VectorIndexRetriever,
    KGTableRetriever,
    KnowledgeGraphRAGRetriever,
)
from typing import List
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core import (
    # Document,
    get_response_synthesizer)

import json
# import uuid
# from multiprocessing import Pool
from knowledge.cache import SimilarCache
# from collections import OrderedDict
import argparse
# import multiprocessing
# import numpy as np


class CustomRetriever(BaseRetriever):
    """Custom retriever that performs both Vector search and Knowledge Graph search"""

    def __init__(self,
                 vector_retriever: VectorIndexRetriever,
                 kg_retriever: KGTableRetriever,
                 mode: str = "OR",
                 similar_threshhold=-1,
                 verbose=False) -> None:
        """Init params."""

        self._vector_retriever = vector_retriever
        self._kg_retriever = kg_retriever
        if mode not in ("AND", "OR"):
            raise ValueError("Invalid mode.")
        self._mode = mode
        self.cache_optim = similar_threshhold >= 0

        self.vector_cache = SimilarCache('vector_cache',
                                         vector_retriever.retrieve,
                                         similar_threshhold=similar_threshhold,
                                         verbose=verbose)
        self.kg_cache = SimilarCache('kg_cache',
                                     kg_retriever.retrieve,
                                     similar_threshhold=similar_threshhold,
                                     verbose=verbose)

    def get_cache_hit(self):
        vector_hit = self.vector_cache.get_cahce_hit()
        kg_hit = self.kg_cache.get_cahce_hit()
        return vector_hit, kg_hit

    def knowledge_conbine(self, vector_nodes, kg_nodes):

        vector_ids = {n.node.node_id for n in vector_nodes}
        kg_ids = {n.node.node_id for n in kg_nodes}

        all_ids = {n.node.node_id: n for n in vector_nodes}
        all_ids.update({n.node.node_id: n for n in kg_nodes})

        if self._mode == "AND":
            combine_ids = vector_ids.intersection(kg_ids)
        else:
            combine_ids = vector_ids.union(kg_ids)

        print(
            f'vector_nodes: {len(vector_ids)}, kg_nodes: {len(kg_ids)}, all_nodes: {len(all_ids)}, combine_nodes: {len(combine_ids)}'
        )

        combine_nodes = [all_ids[rid] for rid in combine_ids]
        return combine_nodes

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """Retrieve nodes given query."""
        retrieve_time = -time.time()
        if self.cache_optim:
            vector_nodes = self.vector_cache.search_nodes(query_bundle)
            kg_nodes = self.kg_cache.search_nodes(query_bundle)
        else:
            vector_nodes = self._vector_retriever.retrieve(query_bundle)
            kg_nodes = self._kg_retriever.retrieve(query_bundle)

        retrieve_time += time.time()

        print(f'retrieve time {retrieve_time}')

        combine_nodes = self.knowledge_conbine(vector_nodes, kg_nodes)

        return combine_nodes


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


# from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
# def get_embedding(query_str, embed_model):
#     embedding = embed_model.get_text_embedding(query_str)
#     return embedding

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',
                        type=str,
                        required=True,
                        help='mode: kg, vector, kg_vector')
    # parser.add_argument('--cache', action='store_true', help='Use cache mode')
    parser.add_argument('--similar', type=float, default=-1, help='cache rate')
    parser.add_argument('--db',
                        required=True,
                        type=str,
                        help='database name, such as --db test')

    parser.add_argument('--llm',
                        choices=[
                            'chatgpt', 'llama2:7b', 'llama2:13b', 'vicuna:7b',
                            'vicuna:13b'
                        ],
                        type=str,
                        help='llm, e.g. openai,llama2:7b,',
                        required=True)

    args = parser.parse_args()
    print(args)

    engine_name = args.mode
    database_name = args.db
    cache_optim = args.similar >= 0
    similar_threshhold = args.similar

    print(
        f'engine_name: {engine_name}, database_name: {database_name}, cache_optim: {cache_optim}, similarly: {similar_threshhold}'
    )

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm)
    # else:
    #     raise NotImplementedError(f'{args.llm} not support!')

    nebula_space_name = database_name
    nebula_db = NebulaDB(nebula_space_name)
    nebula_db.count_edges()
    nebula_db.info()

    if args.llm != 'chatgpt':
        milvus_collection_name = 'rgb_bge'
    else:
        milvus_collection_name = database_name

    milvus_dim = llm_env.dim
    print_text(f'embedd_dim: {milvus_dim}', color='red')
    milvus_db = MilvusDB(milvus_collection_name,
                         milvus_dim,
                         overwrite=False,
                         store=True)

    milvus_db.show_collections_stats()

    # exit(0)

    query_engine = None

    if engine_name == 'kg':
        raise NotImplementedError('not implemented cache')
        nebula_storage_context = nebula_db.get_storage_context()
        graph_rag_retriever = KnowledgeGraphRAGRetriever(
            storage_context=nebula_storage_context,
            graph_traversal_depth=2,
            retriever_mode='keyword',
            verbose=False,
        )
        query_engine = RetrieverQueryEngine.from_args(graph_rag_retriever)
    elif engine_name == 'vector':
        raise NotImplementedError('not implemented cache')
        vector_index = milvus_db.get_vector_index()
        vector_retriever = VectorIndexRetriever(index=vector_index)
        query_engine = vector_index.as_query_engine()
    elif engine_name == 'kg_vector':
        vector_index = milvus_db.get_vector_index()
        vector_retriever = VectorIndexRetriever(index=vector_index)

        nebula_storage_context = nebula_db.get_storage_context()
        graph_rag_retriever = KnowledgeGraphRAGRetriever(
            storage_context=nebula_storage_context,
            graph_traversal_depth=2,
            retriever_mode='keyword',
            verbose=False,
        )

        custom_retriever = CustomRetriever(
            vector_retriever,
            graph_rag_retriever,
            similar_threshhold=similar_threshhold,
            verbose=True)

        response_synthesizer = get_response_synthesizer(
            response_mode=ResponseMode.TREE_SUMMARIZE)

        query_engine = RetrieverQueryEngine(retriever=custom_retriever, )
    else:
        raise NotImplementedError

    assert query_engine

    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "./rag-cache/database/data/en.json")
    print(rgb_data_path)

    # read rgb data
    instances = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    all_query = [instance['query'] for instance in instances]
    print(f'all_query: {len(all_query)}')

    if cache_optim:
        prediction_filename = f'{home_dir}/rag-cache/experiment/log/prediction_en_{engine_name}_{args.llm}_cache_{similar_threshhold}.json'
    else:
        prediction_filename = f'{home_dir}/rag-cache/experiment/log/prediction_en_{engine_name}_{args.llm}.json'

    print(prediction_filename)

    # exit(0)

    # read already compute result
    useddata = {}
    # if os.path.exists(prediction_filename):
    #     with open(prediction_filename) as f:
    #         for line in f:
    #             data = json.loads(line)
    #             useddata[str(data['id']) + data['type']] = data

    # first_instances = 10
    # instances = instances[52:55]
    instances = instances[50:55]

    print(f'instances: {len(instances)}')

    results = []
    # run_time only counts the time spent by query_engine
    run_time = 0
    with open(prediction_filename, 'w') as f:
        for instance in instances:
            id, query, answer = instance['id'], instance['query'], instance[
                'answer']
            k = str(id) + engine_name

            # if k in useddata and query == useddata[k][
            #         'query'] and answer == useddata[k]['answer']:
            #     results.append(useddata[k])
            #     f.write(json.dumps(useddata[k], ensure_ascii=False) + '\n')
            #     continue

            try:
                print_text(f'start processing query_{id}: {query}',
                           color='yellow')
                query_time = -time.time()
                prediction = rag_query(llm_env,
                                       query,
                                       query_engine,
                                       engine_name,
                                       verbose=True)
                query_time += time.time()
                run_time += query_time

                print(
                    f'query: {id}, query_time: {query_time}, run_time: {run_time}'
                )

                label = checkanswer(prediction, answer)

                print_text(
                    f'\nquestion_{id}: {query}\n\nprediction_{id}: {prediction}\n\nanswer_{id}: {answer}\n\nlabel_{id}: {label}\n',
                    color='yellow')

                newinstance = {
                    'id': instance['id'],
                    'type': engine_name,
                    'query': query,
                    'answer': answer,
                    'label': label,
                    'prediction': prediction,
                }
                results.append(newinstance)
                # f.write(json.dumps(newinstance, ensure_ascii=False) + '\n')

            except Exception as e:
                print(f"Query Error: id {id}, query {query}", e)
                continue

    acc = get_accuracy(results)
    print(f'accuracy: {acc:.2%}')
    print(f'run_time: {run_time:.2f}s')

    if cache_optim:
        vector_hit, kg_hit = custom_retriever.get_cache_hit()
        print(
            f'vector cache_hit: {vector_hit}, cache_rate: {vector_hit/len(instances):.3f}'
        )
        print(
            f'kg cache_hit: {kg_hit}, cache_rate: {kg_hit/len(instances):.3f}')
