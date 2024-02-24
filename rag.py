import logging
import sys
import os

# from openai_env import *
from openai_env import service_context, chunk_size, llm
# from llama_index.core import download_loader

from llama_index.readers.wikipedia import WikipediaReader

from llama_index.core import (
#   # download_loader,
  load_index_from_storage,
  VectorStoreIndex,
  KnowledgeGraphIndex,
  StorageContext,
#   ServiceContext,
#   SimpleKeywordTableIndex
)

# from llama_index.indices.base import BaseIndex
# from llama_index.llms import OpenAI
# from llama_index.node_parser import SentenceSplitter
# from llama_index.schema import IndexNode

# from llama_index import (
#     SimpleDirectoryReader,
#     ServiceContext,
#     KnowledgeGraphIndex,
# )


def get_wiki_docs(wiki_pages):
  loader = WikipediaReader()
  wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
  text_length = [len(wiki.text) for wiki in wiki_documents]
  text_ids = [wiki.id_ for wiki in wiki_documents]
  doc_ids = [wiki.doc_id for wiki in wiki_documents]
  logging.info(f'Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}')
  return wiki_documents


from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB

from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import KnowledgeGraphRAGRetriever
from llama_index.core.utils import print_text



if __name__ == '__main__':
  logging.basicConfig(stream=sys.stdout, level=logging.INFO)

  wiki_pages = ["Guardians of the Galaxy Vol. 3", 'Graph_neural_network']


  ##### NebulaGraph
  nebula_space_name = 'test'
  nebula_db = NebulaDB(nebula_space_name, './database/nebula.log')

  ##### Milvus
  milvus_collection_name = 'test'
  milvus_dim = 1536
  milvus_db = MilvusDB(milvus_collection_name, milvus_dim, overwrite=False, log_file='./database/milvus.log')

  # docs = get_wiki_docs(wiki_pages)
  # nebula_db.process_docs(docs)
  # milvus_db.process_docs(docs)


  nebula_db.show_edges()
  nebula_db.count_edges()

  milvus_db.show_all_collections()
  milvus_db.show_collections_stats()
  # milvus_db.show_collections_schema()


  question = "Tell me about Peter Quill?"


  nebula_storage_context = nebula_db.get_storage_context()
  graph_rag_retriever = KnowledgeGraphRAGRetriever(
      storage_context=nebula_storage_context,
      service_context=service_context,
      llm=llm,
      graph_traversal_depth=2,
      retriever_mode='keyword',
  )
  kg_rag_query_engine = RetrieverQueryEngine.from_args(
      graph_rag_retriever, service_context=service_context
  )

  graph_response = kg_rag_query_engine.query(question)
  print_text(f'question: {question}\ngraph_response: {graph_response}\n', color='blue')


  milvus_vector_index = milvus_db.get_vector_index()
  milvus_query_engine = milvus_vector_index.as_query_engine()

  vector_response = milvus_query_engine.query(question)
  
  print_text(f'question: {question}\nvector_response: {vector_response}\n', color='blue')
