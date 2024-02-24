import logging
import sys

# Uncomment to see debug logs
# logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
# logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

# from llama_index.legacy.vector_stores.milvus import MilvusVectorStore
from llama_index.vector_stores.milvus import MilvusVectorStore


from llama_index.core import (
  VectorStoreIndex, 
  SimpleDirectoryReader, 
  Document,
  StorageContext,
  load_index_from_storage,
)

from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    Milvus,
)

from .utils import *


class MilvusDB:
    def __init__(self, collection_name, dim, overwrite=False, server_ip='127.0.0.1', server_port='19530', log_file='./database/milvus.log'):
        self.collection_name = collection_name
        self.dim = dim
        self.overwrite = overwrite
        self.server_ip = server_ip
        self.server_port = server_port
        self.log_file = log_file

        self.client = Milvus(server_ip, server_port)

        self.store = MilvusVectorStore(
            dim=self.dim,
            collection_name=self.collection_name, 
            overwrite=self.overwrite
        )
        self.storage_context = StorageContext.from_defaults(vector_store=self.store)
            
    def get_vector_index(self):
        vector_index = VectorStoreIndex.from_vector_store(vector_store=self.store)
        return vector_index

    def show_all_collections(self):
        print(fmt.format('all collections name'))
        ret = self.client.list_collections()
        print(ret)

    def show_collections_stats(self):
        print(fmt.format(f'stat of {self.collection_name}'))
        ret = self.client.get_collection_stats(self.collection_name)
        print(ret)

    def show_collections_schema(self):
        print(fmt.format(f'schema of {self.collection_name}'))
        ret = self.client.describe_collection(self.collection_name)
        print(ret)


    def process_docs(self, documents):
        # TODO: use bge to generate vector

        # filter documents
        filter_documents = [doc for doc in documents if not is_file_processed(self.log_file, doc.id_)]
        print(f'filter {len(documents) - len(filter_documents)} documents, last {len(filter_documents)} documents.')
        documents = filter_documents

        if len(documents) == 0:
            return


        vec_index = VectorStoreIndex.from_documents(
            documents,
            storage_context=self.storage_context,
            show_progress=True
        )

        for doc in documents:
            append_log(self.log_file, doc.id_)

        return vec_index
