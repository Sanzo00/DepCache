import logging
import sys

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OpenAIEnv, OllamaEnv
import argparse
import os
import json

from utils.base import file_exist
import os
import json

# import QueryBundle
from llama_index.core.indices.query.schema import QueryBundle
# import NodeWithScore
from llama_index.core.schema import NodeWithScore

from typing import List

from utils.base import file_exist

# from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import KnowledgeGraphRAGRetriever, VectorIndexRetriever, BaseRetriever
from llama_index.core.utils import print_text

# create response synthesizer
# from llama_index.core import get_response_synthesizer
# from llama_index.core.response_synthesizers import ResponseMode

# from llama_index.core.prompts.base import PromptTemplate
# from llama_index.core.prompts.prompt_type import PromptType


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


def rag_query(
    query_engine,
    question,
    answer,
    info,
):

    prediction = query_engine.query(question).response
    label = checkanswer(prediction, answer)

    print_text(f"{info}, quesition_{id}: {question}\n", color='blue')
    print_text(f"{info}, answer_{id}: {answer}\n", color='blue')
    print_text(f'{info}, label_{id}: {label}\n', color='blue')


def get_vector_query_engine(db, dim):
    milvus_db = MilvusDB(db, llm_env.dim, overwrite=False, store=True)

    milvus_db.show_collections_stats()

    vector_index = milvus_db.get_vector_index()
    vec_query_engine = vector_index.as_query_engine()
    return vec_query_engine


def get_kg_query_engine(llm_env, db):
    nebula_db = NebulaDB(db)
    nebula_db.show_edges(limits=10)
    nebula_db.count_edges()
    nebula_storage_context = nebula_db.get_storage_context()
    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=False,
        entity_extract_template=llm_env.keyword_extract_prompt_template,
        synonym_expand_template=llm_env.synonym_expand_prompt_template,
        clean_kg_sequences_fn=nebula_db.clean_kg_sequences,
    )
    kg_query_engine = RetrieverQueryEngine.from_args(graph_rag_retriever)
    return kg_query_engine


def get_vector_kg_query_engine(llm_env, db, dim):
    nebula_db = NebulaDB(db)
    nebula_db.show_edges(limits=10)
    nebula_db.count_edges()

    nebula_storage_context = nebula_db.get_storage_context()
    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=False,
        entity_extract_template=llm_env.keyword_extract_prompt_template,
        synonym_expand_template=llm_env.synonym_expand_prompt_template,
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

        print('custom retrieve ids: ')
        for id in ret_ids:
            print(id)

        retrieve_nodes = [combined_dict[rid] for rid in ret_ids]
        return retrieve_nodes


def get_rgb_questions_answer():
    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "rag-cache/data/rgb/en.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"

    # read rgb data
    questions = []
    answers = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            questions.append(json.loads(line)['query'])
            answers.append(json.loads(line)['answer'])
    return questions, answers


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--llm',
                        default='llama3:8b',
                        type=str,
                        help='llm, e.g. (llama2:7b, llama2:13b...)',
                        required=True)

    parser.add_argument('--db', type=str, required=True, help='database name')
    parser.add_argument('--log_path',
                        type=str,
                        default=None,
                        help='log file path')

    args = parser.parse_args()
    print(args)

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    llm_env = OllamaEnv(llm_mode_name=args.llm, timeout=200, port=11434)

    # question = "Tell me about Lebron James?"
    log_path = args.log_path if args.log_path else os.path.expanduser(
        "~/rag-cache/experiment/log")

    # prediction_filename = f'{log_path}/baseline-{args.mode}-{args.llm}-{args.db}.json'

    log_filename = os.path.join(
        log_path, f'baseline-test-query-{args.llm}-{args.db}.log')

    if args.log_path:
        savedStdout = sys.stdout  #保存标准输出流
        file = open(log_filename, 'w')
        sys.stdout = file  #标准输出重定向至文件

    vec_query_engine = get_vector_query_engine(args.db, llm_env.dim)
    kg_query_engine = get_kg_query_engine(llm_env, args.db)
    vector_kg_query_engine = get_vector_kg_query_engine(
        llm_env, args.db, llm_env.dim)

    vector_F_kg_T = sorted([161, 204, 140, 12, 241, 253])
    vector_F_kg_F_vector_kg_T = sorted(
        [288, 131, 296, 10, 143, 149, 247, 24, 127])
    print(vector_F_kg_T)
    print(vector_F_kg_F_vector_kg_T)

    questions, answers = get_rgb_questions_answer()

    for id in vector_F_kg_T:
        question = questions[id]
        answer = answers[id]

        rag_query(vec_query_engine, question, answer, "vector_rag")
        rag_query(kg_query_engine, question, answer, "graph_rag")
        rag_query(vector_kg_query_engine, question, answer, "vector_kg_rag")

    if args.log_path:
        file.close()
        sys.stdout = savedStdout  #标准输出重定向至文件
