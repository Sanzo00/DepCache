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
from llama_index.core import get_response_synthesizer
from llama_index.core.response_synthesizers import ResponseMode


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


from database.cache import SimilarCache


class CustomRetriever(BaseRetriever):
    """Custom retriever that performs both Vector search and Knowledge Graph search"""

    def __init__(self,
                 vector_retriever: VectorIndexRetriever,
                 kg_retriever: KGTableRetriever,
                 mode: str = "OR",
                 cache_optim=False,
                 verbose=False) -> None:
        """Init params."""

        self._vector_retriever = vector_retriever
        self._kg_retriever = kg_retriever
        if mode not in ("AND", "OR"):
            raise ValueError("Invalid mode.")
        self._mode = mode
        self.cache_optim = cache_optim

        self.vector_cache = SimilarCache('vector_cache',
                                         vector_retriever.retrieve,
                                         verbose=verbose)
        self.kg_cache = SimilarCache('kg_cache',
                                     kg_retriever.retrieve,
                                     verbose=verbose)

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


def rag_query(openai_env, question, query_engines, engine_names):
    if not isinstance(query_engines, list):
        query_engines = [query_engines]

    if not isinstance(engine_names, list):
        engine_names = [engine_names]

    assert len(query_engines) == len(
        engine_names), "the number of query_engine and engine_name must equal!"

    query_answer = []
    for engine, name in zip(query_engines, engine_names):

        openai_env.clear_token_counter()
        answer = engine.query(question)
        print_text(f'\nquestion: {question} ({name})\n', color='yellow')
        print_text(f'response: {answer}', color='yellow')
        openai_env.print_token_info()
        query_answer.append(answer)
        print()


def llm_query(question):

    prompt = f"""
You are a helpful, respectful, and honest assistant. Please help me answer the questions below.
---------------------
{question}
---------------------
"""

    # print(prompt)
    openai_env.clear_token_counter()
    norag_time = -time.time()
    out = openai_env.llm.complete(prompt)
    norag_time += time.time()
    openai_env.print_token_info()

    print_text(f'LLM cost {norag_time:.2f}\n', color='green')
    print_text(f'\nquestion: {question} (LLM)\n', color='yellow')
    print_text(f'response: {out.text}\n', color='yellow')


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)

    openai_env = OpenAIEnv()

    ##### NebulaGraph
    nebula_space_name = 'test'
    nebula_db = NebulaDB(nebula_space_name)
    # nebula_db.clear()
    nebula_db.count_edges()
    # nebula_db.show_edges(10000)

    ##### Milvus
    milvus_collection_name = 'test'
    milvus_dim = 1536
    milvus_db = MilvusDB(milvus_collection_name,
                         milvus_dim,
                         overwrite=False,
                         store=True)

    milvus_db.show_collections_stats()
    # milvus_db.clear()
    # milvus_db.show_collections_stats()

    wiki_pages = ["Peaky_Blinders_(TV_series)"]

    current_directory = os.getcwd()
    graph_data_dir = os.path.join(current_directory,
                                  './data/Peaky_Blinders_graph')
    vector_data_dir = os.path.join(current_directory,
                                   './data/Peaky_Blinders_vector')

    # print(f'graph_data_dir: {graph_data_dir}')
    # print(f'vector_data_dir: {vector_data_dir}')

    docs = get_wiki_docs(wiki_pages)

    # kg_index = nebula_db.process_docs(docs, data_dir=graph_data_dir)
    kg_index = nebula_db.process_docs(docs,
                                      data_dir=graph_data_dir,
                                      extract_fn=extract_triplets)

    vector_index = milvus_db.process_docs(docs, data_dir=vector_data_dir)

    nebula_storage_context = nebula_db.get_storage_context()

    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=True,
    )

    vector_index = milvus_db.get_vector_index()
    # process_docs(docs, data_dir=vector_data_dir)
    vector_retriever = VectorIndexRetriever(index=vector_index)

    graph_rag_query_engine = RetrieverQueryEngine.from_args(
        graph_rag_retriever, )

    vector_query_engine = vector_index.as_query_engine()

    custom_retriever = CustomRetriever(vector_retriever,
                                       graph_rag_retriever,
                                       verbose=True,
                                       cache_optim=True)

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
    question = "Tell me about Peaky Blinders?"
    rag_query(openai_env, question, custom_query_engine, "graph_vector")

    question = "Could you provide me with information on Peaky Blinders?"
    rag_query(openai_env, question, custom_query_engine, "graph_vector")

    question = "Tell me about Sanzo?"
    rag_query(openai_env, question, custom_query_engine, "graph_vector")
