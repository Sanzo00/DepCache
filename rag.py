import logging
import sys
import os

# from llama_index.core import download_loader
from utils.openai_env import OpenAIEnv
from llama_index.readers.wikipedia import WikipediaReader
from llama_index.core import (
    download_loader,
    load_index_from_storage,
    VectorStoreIndex,
    KnowledgeGraphIndex,
    StorageContext,
    ServiceContext,
    SimpleKeywordTableIndex,
)

from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB

from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import KnowledgeGraphRAGRetriever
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


if __name__ == '__main__':
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    nebula_space_name = 'test'
    milvus_collection_name = 'test'

    ##### NebulaGraphOpenAIEnv
    nebula_db = NebulaDB(nebula_space_name)
    # nebula_db.clear()
    # nebula_db.show_edges()
    nebula_db.count_edges()

    ##### Milvus
    milvus_dim = 1536
    milvus_db = MilvusDB(
        milvus_collection_name,
        milvus_dim,
        overwrite=False,
    )

    milvus_db.show_all_collections()
    milvus_db.show_collections_stats()
    # milvus_db.clear()

    wiki_pages = ["Guardians of the Galaxy Vol. 3"]

    current_directory = os.getcwd()
    graph_data_dir = os.path.join(current_directory, './data/storage_graph')
    vector_data_dir = os.path.join(current_directory, './data/storage_vector')

    print(f'graph_data_dir: {graph_data_dir}')
    print(f'vector_data_dir: {vector_data_dir}')

    openai_env = OpenAIEnv()

    docs = get_wiki_docs(wiki_pages)
    kg_index = nebula_db.process_docs(docs, data_dir=graph_data_dir)
    vector_index = milvus_db.process_docs(docs, data_dir=vector_data_dir)

    kg_query_engine = kg_index.as_query_engine()
    vector_query_engine = vector_index.as_query_engine()

    question = "Tell me about Peter Quill?"
    print_text(f'question: {question}\n')

    graph_response = kg_query_engine.query(question)
    print_text(f'graph_response: {graph_response}\n', color='blue')

    vector_response = vector_query_engine.query(question)
    print_text(f'vector_response: {vector_response}\n', color='blue')
