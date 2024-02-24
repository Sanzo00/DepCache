import logging
import sys
import os

# from openai_env import *
from openai_env import service_context, chunk_size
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



def create_dir(path=None):
  if path and not os.path.exists(path):
    os.makedirs(path)


def get_wiki_docs(wiki_pages):
  loader = WikipediaReader()
  wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
  text_length = [len(wiki.text) for wiki in wiki_documents]
  text_ids = [wiki.id_ for wiki in wiki_documents]
  doc_ids = [wiki.doc_id for wiki in wiki_documents]
  logging.info(f'Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}')
  return wiki_documents


def store_vector_index(docs, data_dir):
  create_dir(data_dir)
  try:
    storage_context = StorageContext.from_defaults(persist_dir=data_dir)
    vector_index = load_index_from_storage(
        storage_context=storage_context,
        service_context=service_context,
        show_progress=True,
    )
    index_loaded = True
    logging.info(f"vector index alread store to {data_dir}.")
  except:
    index_loaded = False
  
  if not index_loaded:
    vector_index = VectorStoreIndex.from_documents(
      documents=docs,
      service_context=service_context,
      show_progress=True,
    )
    vector_index.storage_context.persist(persist_dir=data_dir)
    logging.info(f"vector index store to {data_dir}.")
  
  return vector_index



def get_vector_index(data_dir):
  try:
    storage_context = StorageContext.from_defaults(persist_dir=data_dir)
    vector_index = load_index_from_storage(
        storage_context=storage_context,
        service_context=service_context,
        show_progress=True,
    )
    logging.info(f"vector index load from {data_dir}.")
  except:
    assert False, "There is no vector_index, please call store_vector_index first!"
  
  return vector_index


from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB


if __name__ == '__main__':
  logging.basicConfig(stream=sys.stdout, level=logging.INFO)

  wiki_pages = ["Guardians of the Galaxy Vol. 3", 'Graph_neural_network']

  docs = get_wiki_docs(wiki_pages)

  ##### NebulaGraph
  nebula_space_name = 'test'
  nebula_db = NebulaDB(nebula_space_name, './database/nebula.log')

  nebula_db.process_docs(docs)
  nebula_db.show_edges()
  nebula_db.count_edges()


  ##### Milvus
  milvus_collection_name = 'test'
  milvus_dim = 1536

  milvus_db = MilvusDB(milvus_collection_name, milvus_dim, overwrite=False, log_file='./database/milvus.log')

  # milvus_db.process_docs(docs)

  milvus_db.show_all_collections()
  milvus_db.show_collections_stats()
  milvus_db.show_collections_schema()