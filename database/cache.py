from database.milvus import MilvusDB

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")

from database.milvus import MilvusDB
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
from collections import OrderedDict


class SimilarCache:

    def __init__(self, db_name, retrieve_nodes, capacity=10000, verbose=False):
        self.db_name = db_name
        self.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-large-en-v1.5")
        self.embed_dim = 1024
        # self.embed_dim = 4

        self.cache_db = MilvusDB(self.db_name,
                                 self.embed_dim,
                                 overwrite=True,
                                 metric='COSINE',
                                 verbose=verbose)
        self.cache_db.create()

        self.cache_lru = OrderedDict()
        self.cache_id = 0

        self.capacity = capacity
        self.verbose = verbose
        self.retrieve_nodes = retrieve_nodes

    # Transfer query into embedding
    def get_embedding(self, query_str):
        embedding = self.embed_model.get_text_embedding(query_str)
        # embedding = [1,2,3,4]
        return embedding

    def info(self):
        print(
            f'##### (info): cache has {len(self.cache_lru)} embeddings, cache_id {self.cache_id}'
        )
        for k, v in self.cache_lru.items():
            print(k, v)

    #  def update_cache(self, embedding):
    #     if self.cache_lru.has_key(embedding):
    #         self.cache_lru.move_to_end(embedding)
    #     else:
    #         if len(self.cache_lru) >= self.capacity:
    #             self.cache_lru.popitem(last=False)
    #         self.cache_lru[embedding] = retrieve_nodes()
    #     return self.cache_lru[embedding]

    def search_nodes(self, query_str, threshold=0.8):
        if self.verbose:
            print(f'\n#####query: {query_str}')
        # First, get the query's embedding
        query_embedding = self.get_embedding(query_str)

        # similar_embedding = self.cache_db.search(query_embedding, threshold)
        ids, distances = self.cache_db.search([query_embedding], limit=1)

        if self.verbose:
            print(f'ids: {ids}, distances: {distances}')

        id = ids[0] if len(ids) > 0 and distances[0] >= threshold else None
        # Update cache and kv based on the similar_embedding results
        if id is not None:
            self.cache_lru.move_to_end(id)
        else:
            if self.verbose:
                print(f'query_embedding has no similar embedding')
            if len(self.cache_lru) >= self.capacity:
                rm_k, rm_v = self.cache_lru.popitem(last=False)
                self.cache_db.delete(rm_k)
                if self.verbose:
                    print(f'remote first embedding in lru ({rm_k}, {rm_v})')

            # TODO: parellel lock cachd_id
            self.cache_db.insert([[self.cache_id], [query_embedding]])
            self.cache_lru[self.cache_id] = self.retrieve_nodes(query_str)
            if self.verbose:
                print(
                    f'insert (cache_id, nodes) ({self.cache_id}, {query_str})')
            id = self.cache_id
            self.cache_id += 1

        similar_nodes = self.cache_lru.get(id, [])
        if self.verbose:
            print(f'similar_nodes: {similar_nodes}')

        return similar_nodes


if __name__ == '__main__':

    def retrieve_nodes(query):
        return [query, query]

    cache = SimilarCache('test_cache', retrieve_nodes)

    query = "hello world"
    embed = cache.get_embedding(query)
    print(len(embed))

    cache.search_nodes("hello world")
    cache.info()

    cache.search_nodes("hello 123")
    cache.info()

    cache.search_nodes("good bye")
    cache.info()

    cache.search_nodes("hello world")
    cache.info()
