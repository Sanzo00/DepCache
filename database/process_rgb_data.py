import logging
import sys
import os
import time

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.openai_env import OpenAIEnv
from utils.extract import extract_triplets

from llama_index.core.utils import print_text
from llama_index.readers.wikipedia import WikipediaReader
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

from llama_index.core import (Document, get_response_synthesizer)

import json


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


import uuid, random


def get_fix_uuid(base_name, number):
    namespace = uuid.UUID('00000000-0000-0000-0000-000000000000')
    name_list = [f'{base_name}_{i}' for i in range(number)]
    uuid_list = [uuid.uuid5(namespace, name) for name in name_list]
    return uuid_list


def process_data(docs, name):
    process_time = -time.time()
    graph_data_dir = os.path.join(home_dir,
                                  f'./rag-cache/database/data/{name}_graph')
    vector_data_dir = os.path.join(home_dir,
                                   f'./rag-cache/database/data/{name}_vector')

    kg_index = nebula_db.process_docs(docs, data_dir=graph_data_dir)
    # kg_index = nebula_db.process_docs(docs,
    #                                   data_dir=graph_data_dir
    #                                   extract_fn=extract_triplets)

    vector_index = milvus_db.process_docs(docs, data_dir=vector_data_dir)
    process_time += time.time()
    print(f'processing data cost {process_time}')

    return kg_index, vector_index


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
    if type(ground_truth) is not list:
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        if type(instance) == list:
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


def multi_rag_query(openai_env,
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
            openai_env.clear_token_counter()
            answer = engine.query(question)
            openai_env.print_token_info()
            answer_list.append(answer.response)

            if verbose:
                print_text(f'\nquestion: {question} ({name})\n',
                           color='yellow')
                print_text(f'response: {answer}', color='yellow')
                print()
        query_answer.append(answer_list)
    return query_answer


def rag_query(openai_env, question, query_engine, engine_name, verbose=False):

    if verbose:
        openai_env.clear_token_counter()

    answer = query_engine.query(question)

    if verbose:
        openai_env.print_token_info()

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

    openai_env = OpenAIEnv()

    nebula_space_name = 'rgb'
    nebula_db = NebulaDB(nebula_space_name)
    nebula_db.count_edges()
    nebula_db.info()

    # nebula_db.clear()

    milvus_collection_name = 'rgb'
    milvus_dim = openai_env.dim
    milvus_db = MilvusDB(milvus_collection_name,
                         milvus_dim,
                         overwrite=False,
                         store=True)

    milvus_db.show_collections_stats()
    # milvus_db.clear()
    # milvus_db.show_collections_stats()
    # exit(-1)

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

    #### for test
    first_instances = 5
    rgb_docs = rgb_docs[:first_instances]

    test_alpha_count = sum([len(x.text) for x in rgb_docs])
    test_word_count = sum([len(x.text.split(' ')) for x in rgb_docs])
    print(
        f'rgb_docs: {len(rgb_docs)}, alpha: {test_alpha_count}, word_count: {test_word_count}'
    )

    # questions = query_list[:first_instances]
    # ground_truths = answer_list[:first_instances]

    # print('first instances query and answer:')
    # for query, answer in zip(questions, ground_truths):
    #     print(query, '\n', answer, '\n')
    # print()

    # # update document id
    # uuid_list = get_fix_uuid('rgb_data', len(text_list))
    # for doc,id in zip(rgb_docs, uuid_list):
    #     doc.doc_id = id

    # print(rgb_docs[0].doc_id)
    # print(rgb_docs[100].doc_id)
    # print(rgb_docs[-1].doc_id)

    # wiki_pages = ["Peaky_Blinders_(TV_series)"]
    # docs = get_wiki_docs(wiki_pages)

    # processing rgb data
    process_data(rgb_docs, 'rgb')

    vector_index = milvus_db.get_vector_index()
    vector_retriever = VectorIndexRetriever(index=vector_index)
    vector_query_engine = vector_index.as_query_engine()

    nebula_storage_context = nebula_db.get_storage_context()
    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=True,
    )
    graph_rag_query_engine = RetrieverQueryEngine.from_args(
        graph_rag_retriever)

    custom_retriever = CustomRetriever(vector_retriever, graph_rag_retriever)

    response_synthesizer = get_response_synthesizer(
        response_mode=ResponseMode.TREE_SUMMARIZE)

    custom_query_engine = RetrieverQueryEngine(
        retriever=custom_retriever,
        # response_synthesizer=response_synthesizer,
    )

    query_engines = [
        vector_query_engine, graph_rag_query_engine, custom_query_engine
    ]
    engine_names = ['vector', 'graph_rag', 'graph_vector']

    # question = "Tell me about Tommy shelby?"
    # question = "Tell me about Peaky Blinders?"

    # llm_query(question)
    # rag_query(openai_env, question, query_engines, engine_names)
    # rag_query(openai_env, question, graph_rag_query_engine, "graph_rag")
    # rag_query(openai_env, question, custom_query_engine, "graph_vector")

    # test cache optim

    prediction_filename = f'{home_dir}/rag-cache/database/data/prediction_en.json'

    print(prediction_filename)

    useddata = {}
    if os.path.exists(prediction_filename):
        with open(prediction_filename) as f:
            for line in f:
                data = json.loads(line)
                useddata[str(data['id']) + data['type']] = data

    engine_name = 'graph_vector'

    results = []
    with open(prediction_filename, 'w') as f:
        for instance in instances[:first_instances]:
            id = instance['id']
            query = instance['query']
            answer = instance['answer']

            k = str(id) + engine_name

            if k in useddata and query == useddata[k][
                    'query'] and answer == useddata[k]['answer']:
                results.append(useddata[k])
                f.write(json.dumps(useddata[k], ensure_ascii=False) + '\n')
                continue

            try:
                prediction = rag_query(openai_env,
                                       query,
                                       custom_query_engine,
                                       engine_name,
                                       verbose=True)
                label = checkanswer(prediction, answer, verbose=True)

                newinstance = {
                    'id': instance['id'],
                    'type': engine_name,
                    'query': query,
                    'answer': answer,
                    'label': label,
                    'prediction': prediction,
                }
                results.append(newinstance)
                f.write(json.dumps(newinstance, ensure_ascii=False) + '\n')

            except Exception as e:
                print("Error:", e)
                continue

    print('accuracy: ', get_accuracy(results))

    # question = 'When is the premiere of "Carole King & James Taylor: Just Call Out My Name"?'

    # question = questions[0]
    # ground_truth = ground_truths[0]

    # prediction = rag_query(openai_env, question, custom_query_engine, engine_name, verbose=True)
    # label = checkanswer(prediction, ground_truth, verbose=True)

    # newinstance = {
    #     'id': instance['id'],
    #     'type': engine_name,
    #     'query': question,
    #     'answer': ground_truth,
    #     'label': label,
    #     'prediction': answer,
    # }

    # question = 'The genre of the drama "Good Sam" is what?'
    # rag_query(openai_env, question, custom_query_engine, "graph_vector")

    # question = 'Who won the 2022 Citrus Bowl?'
    # rag_query(openai_env, question, custom_query_engine, "graph_vector")

    # question = "Could you provide me with information on Peaky Blinders?"
    # rag_query(openai_env, question, custom_query_engine, "graph_vector")

    # question = "Tell me about Sanzo?"
    # rag_query(openai_env, question, custom_query_engine, "graph_vector")
