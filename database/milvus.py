import logging
import sys

# Uncomment to see debug logs
# logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
# logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document
from llama_index.legacy.vector_stores.milvus import MilvusVectorStore
from llama_index.core import StorageContext

from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    Milvus,
)

milvus_ip = '127.0.0.1'
milvus_port = '19530'

fmt = "\n=== {:30} ===\n"

client = Milvus(milvus_ip, milvus_port)


# def milvus_execute_query(expr="", output_fields=["count(*)"], **kwargs):
#     collection = Collection(collection_name)
#     collection.load()
#     res = collection.query(expr=expr, output_fields=output_fields, **kwargs)
#     collection.release()
#     return res


# def milvus_count():
#     collection = Collection(collection_name)
#     collection.load()
#     print(f'###### milvus query: count(*)')
#     res = collection.query(expr="", output_fields=['count(*)'])
#     print(res, res[0])
#     collection.release()

def show_all_collections():
  print(fmt.format('all collections name'))
  ret = client.list_collections()
  print(ret)


def show_collections_stats(collection_name):
  print(fmt.format(f'stat of {collection_name}'))
  ret = client.get_collection_stats(collection_name)
  print(ret)


def show_collections_schema(collection_name):
  print(fmt.format(f'schema of {collection_name}'))
  ret = client.describe_collection(collection_name)
  print(ret)


def milvus_process_docs(documents, collection_name, overwrite=False):
    # TODO: Filter out documents that have been processed, which can be achieved using log files.
    # TODO: use bge to extract the kg elements.

    # milvus_vector_store = MilvusVectorStore(dim=1536, overwrite=False)
    milvus_vector_store = MilvusVectorStore(dim=1536, collection_name=collection_name, overwrite=overwrite)
    milvus_storage_context = StorageContext.from_defaults(vector_store=milvus_vector_store)

    vec_index = VectorStoreIndex.from_documents(
        documents, 
        storage_context=milvus_storage_context,
        show_progress=True
    )
    return vec_index