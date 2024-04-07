import logging
import sys

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OpenAIEnv, OllamaEnv
import argparse
import os
import json
import time

# import QueryBundle
from llama_index.core.indices.query.schema import QueryBundle
# import NodeWithScore
from llama_index.core.schema import NodeWithScore

from typing import List

from utils.utils import file_exist

# from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import KnowledgeGraphRAGRetriever, VectorIndexRetriever, BaseRetriever
from llama_index.core.utils import print_text

# create response synthesizer
# from llama_index.core import get_response_synthesizer
# from llama_index.core.response_synthesizers import ResponseMode

from llama_index.core.prompts.base import PromptTemplate
from llama_index.core.prompts.prompt_type import PromptType

keyword_extract_prompt = (
    "A question is provided below. Given the question, extract up to {max_keywords} "
    "keywords from the text. Focus on extracting the keywords that we can use "
    "to best lookup answers to the question. Avoid stopwords.\n"
    "Note, result should be in the following comma-separated format: 'KEYWORDS: <keywords>\n"
    # "Only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "{question}\n"
    "---------------------\n"
    "KEYWORDS: ")
keyword_extract_prompt_template = PromptTemplate(
    keyword_extract_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)

synonym_expand_prompt = (
    "Generate synonyms or possible form of keywords up to {max_keywords} in total,"
    "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
    "Provide all synonyms of keywords in comma-separated format: 'SYNONYMS: <synonyms>'\n"
    # "Note, result should be in one-line with only one 'SYNONYMS: ' prefix\n"
    # "Note, result should be in the following comma-separated format: 'SYNONYMS: <synonyms>\n"
    # "Only response the results, do not say any word or explain.\n"
    "Note, result should be in one-line, only response the results, do not say any word or explain.\n"
    "---------------------\n"
    "KEYWORDS: {question}\n"
    "---------------------\n"
    "SYNONYMS: ")

synonym_expand_prompt_template = PromptTemplate(
    synonym_expand_prompt,
    prompt_type=PromptType.QUERY_KEYWORD_EXTRACT,
)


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

    return labels


def get_accuracy(results):
    tt = 0
    for i in results:
        label = i['label']
        if 0 not in label and 1 in label:
            tt += 1
    return tt / len(results)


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


def rgb_test(prediction_filename, query_engine, engine_name):
    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "./rag-cache/database/data/en.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"
    print(rgb_data_path)

    # read rgb data
    instances = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    # instances = instances[:10]
    print(f'instances: {len(instances)}')

    all_query = [instance['query'] for instance in instances]
    print(f'all_query: {len(all_query)}')

    # read already compute result
    useddata = {}
    if os.path.exists(prediction_filename):
        with open(prediction_filename) as f:
            for line in f:
                data = json.loads(line)
                useddata[str(data['id']) + data['type']] = data

    results = []
    # run_time only counts the time spent by query_engine
    run_time = 0
    with open(prediction_filename, 'w') as f:
        for instance in instances:
            id, query, answer = instance['id'], instance['query'], instance[
                'answer']
            k = str(id) + engine_name

            if k in useddata and query == useddata[k][
                    'query'] and answer == useddata[k]['answer']:
                results.append(useddata[k])
                f.write(json.dumps(useddata[k], ensure_ascii=False) + '\n')
                continue

            try:
                print_text(f'start processing query_{id}: {query}\n',
                           color='yellow')
                query_time = -time.time()
                prediction = rag_query(llm_env,
                                       query,
                                       query_engine,
                                       engine_name,
                                       verbose=True)
                query_time += time.time()
                run_time += query_time

                print_text(
                    f'query: {id}, query_time: {query_time}, run_time: {run_time}',
                    color='red')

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
                f.write(json.dumps(newinstance, ensure_ascii=False) + '\n')

            except Exception as e:
                print_text(f"Query Error: id {id}, query {query}, error {e}\n",
                           color='red')
                continue

    acc = get_accuracy(results)
    print(f'{engine_name}, accuracy: {acc:.2%}')
    print(f'{engine_name}, run_time: {run_time:.2f}s')


def get_vector_query_engine(db, dim):
    milvus_db = MilvusDB(db, llm_env.dim, overwrite=False, store=True)

    milvus_db.show_collections_stats()

    vector_index = milvus_db.get_vector_index()
    vec_query_engine = vector_index.as_query_engine()
    return vec_query_engine


def get_kg_query_engine(db):
    nebula_db = NebulaDB(db)
    nebula_db.show_edges(limits=10)
    nebula_db.count_edges()

    nebula_storage_context = nebula_db.get_storage_context()
    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=False,
        entity_extract_template=keyword_extract_prompt_template,
        synonym_expand_template=synonym_expand_prompt_template,
        clean_kg_sequences_fn=nebula_db.clean_kg_sequences,
    )
    kg_query_engine = RetrieverQueryEngine.from_args(graph_rag_retriever)
    return kg_query_engine


def get_vector_kg_query_engine(db, dim):
    nebula_db = NebulaDB(db)
    nebula_db.show_edges(limits=10)
    nebula_db.count_edges()

    nebula_storage_context = nebula_db.get_storage_context()
    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=False,
        entity_extract_template=keyword_extract_prompt_template,
        synonym_expand_template=synonym_expand_prompt_template,
        clean_kg_sequences_fn=nebula_db.clean_kg_sequences,
    )

    milvus_db = MilvusDB(db, dim, overwrite=False, store=True)

    milvus_db.show_collections_stats()

    vector_index = milvus_db.get_vector_index()
    vector_retriever = VectorIndexRetriever(index=vector_index)

    custom_retriever = CustomRetriever(vector_retriever,
                                       graph_rag_retriever,
                                       mode='OR')

    custom_query_engine = RetrieverQueryEngine(retriever=custom_retriever, )

    return custom_query_engine


class CustomRetriever(BaseRetriever):
    """Custom retriever that performs both Vector search and Knowledge Graph search"""

    def __init__(self,
                 vector_retriever: VectorIndexRetriever,
                 kg_retriever: KnowledgeGraphRAGRetriever,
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

        if self._mode == "AND":
            retrieve_ids = vector_ids.intersection(kg_ids)
        else:
            retrieve_ids = vector_ids.union(kg_ids)

        ret_ids = retrieve_ids

        for id in ret_ids:
            print(id)

        retrieve_nodes = [combined_dict[rid] for rid in ret_ids]
        return retrieve_nodes


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm',
                        choices=[
                            'chatgpt', 'llama2:7b', 'llama2:13b', 'llama2:70b',
                            'vicuna:7b', 'vicuna:13b', 'vicuna:33b'
                        ],
                        type=str,
                        help='llm, e.g. (llama2:7b, llama2:13b...)',
                        required=True)

    parser.add_argument('--db', type=str, required=True, help='database name')
    parser.add_argument('--mode',
                        type=str,
                        required=True,
                        help='vector, kg, or vector_kg')

    args = parser.parse_args()
    print(args)

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    if args.llm == 'chatgpt':
        llm_env = OpenAIEnv()
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm, timeout=200)

    # question = "Tell me about Lebron James?"
    home_dir = os.path.expanduser("~")
    prediction_filename = f'{home_dir}/rag-cache/experiment/log/baseline_{args.mode}_{args.llm}.json'
    print(f'prediction_filename: {prediction_filename}')

    if args.mode == 'vector':
        vec_query_engine = get_vector_query_engine(args.db, llm_env.dim)
        # rag_query(llm_env, question, vec_query_engine, 'vector_engine')

        rgb_test(prediction_filename, vec_query_engine, "vector_engine")

    elif args.mode == 'kg':
        kg_query_engine = get_kg_query_engine(args.db)
        # question = "How much did Avatar: The Way of Water earn in its debut weekend at U.S.?"
        # rag_query(llm_env, question, kg_query_engine, 'kg_engine')

        rgb_test(prediction_filename, kg_query_engine, "kg_engine")
    elif args.mode == 'vector_kg':
        vector_kg_query_engine = get_vector_kg_query_engine(
            args.db, llm_env.dim)
        rgb_test(prediction_filename, vector_kg_query_engine,
                 "vector_kg_engine")
