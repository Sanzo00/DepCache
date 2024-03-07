import logging
import sys
import os

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.openai_env import OpenAIEnv

from llama_index.core import (
    download_loader,
    load_index_from_storage,
    VectorStoreIndex,
    KnowledgeGraphIndex,
    StorageContext,
    SimpleKeywordTableIndex,
    SimpleDirectoryReader,
    ServiceContext,
    KnowledgeGraphIndex,
)

from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import KnowledgeGraphRAGRetriever, KGTableRetriever
from llama_index.core.utils import print_text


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


# import tiktoken
# from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
# from llama_index.core import Settings

# llm_mode_name = "gpt-3.5-turbo"
# token_counter = TokenCountingHandler(
#     tokenizer=tiktoken.encoding_for_model(llm_mode_name).encode,
#     verbose=True,  # set to true to see usage printed to the console
# )

# # Settings.callback_manager = CallbackManager([token_counter])

# def clear_token_counter():
#     token_counter.reset_counts()

# def print_token_info():
#     print_text(
#         f"\nEmbedding Tokens: {token_counter.total_embedding_token_count}\n"
#         f"LLM Prompt Tokens: {token_counter.prompt_llm_token_count}\n"
#         f"LLM Completion Tokens: {token_counter.completion_llm_token_count}\n"
#         f"Total LLM Token Count: {token_counter.total_llm_token_count}\n",
#         color='red'
#     )

# import QueryBundle
from llama_index.core.indices.query.schema import QueryBundle
# import NodeWithScore
from llama_index.core.schema import NodeWithScore

# Retrievers
from llama_index.core.retrievers import BaseRetriever, VectorIndexRetriever, KGTableRetriever

from typing import List

from llama_index.core.query_engine import RetrieverQueryEngine

# create response synthesizer
from llama_index.core import get_response_synthesizer
from llama_index.core.response_synthesizers import ResponseMode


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


def query(openai_env, question, query_engines, engine_names):
    print_text(f'\nquestion: {question}\n', color='yellow')
    if not isinstance(query_engines, list):
        query_engines = [query_engines]

    query_answer = []
    for engine, name in zip(query_engines, engine_names):
        openai_env.clear_token_counter()
        answer = engine.query(question)
        print_text(f'{name}: {answer}', color='blue')
        openai_env.print_token_info()
        query_answer.append(answer)
        print()


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    openai_env = OpenAIEnv()

    ##### NebulaGraph
    nebula_space_name = 'test'
    nebula_db = NebulaDB(nebula_space_name, './database/nebula.log')
    # nebula_db.clear()
    nebula_db.show_edges(limits=10)
    nebula_db.count_edges()

    ##### Milvus
    milvus_collection_name = 'test'
    milvus_dim = 1536
    milvus_db = MilvusDB(milvus_collection_name,
                         milvus_dim,
                         overwrite=False,
                         log_file='./database/milvus.log')

    milvus_db.show_all_collections()
    milvus_db.show_collections_stats()

    # milvus_db.clear()
    # milvus_db.show_collections_stats()

    wiki_pages = ['Graph_neural_network']
    wiki_pages = ['2023 in science']
    wiki_pages = ["Guardians of the Galaxy Vol. 3"]
    wiki_pages = ["2023 in science"]
    wiki_pages = ["LeBron_James"]

    docs = get_wiki_docs(wiki_pages)

    kg_index = nebula_db.process_docs(docs)
    vector_index = milvus_db.process_docs(docs)

    # # otherwise, you can access the count directly
    # print(token_counter.total_embedding_token_count)

    # # reset the counts at your discretion!
    # token_counter.reset_counts()

    # # also track prompt, completion, and total LLM tokens, in addition to embeddings
    # response = vector_index.as_query_engine().query("What did the author do growing up?")
    # print(
    #     "Embedding Tokens: ",
    #     token_counter.total_embedding_token_count,
    #     "\n",
    #     "LLM Prompt Tokens: ",
    #     token_counter.prompt_llm_token_count,
    #     "\n",
    #     "LLM Completion Tokens: ",
    #     token_counter.completion_llm_token_count,
    #     "\n",
    #     "Total LLM Token Count: ",
    #     token_counter.total_llm_token_count,
    # )

    # create custom retriever
    vector_retriever = VectorIndexRetriever(index=vector_index)
    kg_retriever = KGTableRetriever(index=kg_index,
                                    retriever_mode='keyword',
                                    include_text=False)
    custom_retriever = CustomRetriever(vector_retriever, kg_retriever)

    kg_retriever_text = KGTableRetriever(index=kg_index,
                                         retriever_mode='keyword',
                                         include_text=True)
    custom_retriever_text = CustomRetriever(vector_retriever,
                                            kg_retriever_text)

    response_synthesizer = get_response_synthesizer(
        # service_context=service_context,
        response_mode=ResponseMode.TREE_SUMMARIZE)

    # create query engine

    vector_query_engine = vector_index.as_query_engine()

    kg_keyword_query_engine_with_text = kg_index.as_query_engine(
        include_text=True,
        retriever_mode='keyword',
        response_mode="tree_summarize",
    )

    kg_keyword_query_engine = kg_index.as_query_engine(
        include_text=False,
        retriever_mode='keyword',
        response_mode="tree_summarize",
    )

    custom_query_engine = RetrieverQueryEngine(
        retriever=custom_retriever,
        response_synthesizer=response_synthesizer,
    )

    custom_query_engine_text = RetrieverQueryEngine(
        retriever=custom_retriever_text,
        response_synthesizer=response_synthesizer,
    )

    nebula_storage_context = nebula_db.get_storage_context()
    graph_rag_retriever = KnowledgeGraphRAGRetriever(
        storage_context=nebula_storage_context,
        # service_context=service_context,
        # llm=llm,
        graph_traversal_depth=2,
        retriever_mode='keyword',
        verbose=True,
    )
    kg_rag_query_engine = RetrieverQueryEngine.from_args(
        graph_rag_retriever,
        # service_context=service_context
    )

    # query_engines = [vector_query_engine, kg_keyword_query_engine, kg_keyword_query_engine_with_text, custom_query_engine, custom_query_engine_text,kg_rag_query_engine]
    # engine_names = ['vector', 'kg_keyword', 'kg_keyword_text', 'graph + vector', 'graph + vector (text)', 'kg_rag']

    query_engines = [
        vector_query_engine, kg_keyword_query_engine,
        kg_keyword_query_engine_with_text, custom_query_engine_text
    ]
    engine_names = [
        'vector', 'kg_keyword', 'kg_keyword_text', 'graph + vector (text)'
    ]

    question = "Tell me about Gamora?"
    question = "Tell me events about NASA"
    question = "Tell me events about Attention"
    question = "Tell me events about Alphafold"
    question = "Tell me events about GNN"
    question = "Tell me about Peter Quill?"
    question = "Tell me about Lebron James?"

    # question = "With which NBA team did LeBron James begin his professional career?"
    # query(question, query_engines, engine_names)

    question = "What are the major achievements and honors in LeBron James' career, including details about the teams he has played for, and how his playing style and leadership have influenced his teams?"

    question = "Throughout LeBron James' career, which other NBA stars did he form significant partnerships with? Provide specific information about the achievements and events during these collaborations."

    question = "Describe the major individual awards LeBron James has achieved in his career, and specify the seasons in which he received these awards."

    question = "Compare LeBron James' performance with the Miami Heat and Los Angeles Lakers, considering the differences in scoring numbers, leadership, and contributions to the team."

    question = "Please provide a detailed comparison of LeBron James' career performance with the Miami Heat and the Los Angeles Lakers, including his average statistics, awards and achievements, as well as his leadership and contributions to both teams."

    prompt = f"""
        You are a helpful, respectful, and honest assistant. Please help me answer the questions below.
        ---------------------
        {question}
        ---------------------
    """

    print(prompt)
    import time
    openai_env.clear_token_counter()

    norag_time = -time.time()
    out = openai_env.llm.complete(prompt)
    norag_time += time.time()
    openai_env.print_token_info()
    print(f'no rag {norag_time:.2f} answer:\n{out.text}')

    # exit(-1)

    query(openai_env, question, query_engines, engine_names)

    # kg_retriever = KGTableRetriever(index=kg_index, retriever_mode='keyword', include_text=False)
    # kg_nodes = kg_retriever.retrieve(question)

    # print(type(ret), len(ret), type(ret[0]))
