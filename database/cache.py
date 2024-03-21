from database.milvus import MilvusDB
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from collections import OrderedDict


class SimilarCache:

    def __init__(self,
                 db_name,
                 retrieve_nodes,
                 capacity=10000,
                 verbose=False,
                 similar_threshhold=0.8,
                 embed_model=False):
        self.db_name = db_name
        # if embed_model:
        #     self.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")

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
        self.cache_hit = 0
        self.threshold = similar_threshhold

    # Transfer query into embedding
    def get_embedding(self, query_str):
        embedding = self.embed_model.get_text_embedding(query_str)
        # embedding = [1,2,3,4]
        return embedding

    def clear(self):

        self.cache_db.show_collections_stats()
        print(f'cache_lru: {len(self.cache_lru)}, cache_hit: {self.cahce_hit}')

        self.cache_hit = 0
        self.cache_lru.clear()
        self.cache_db.clear()

        self.cache_db.show_collections_stats()
        print(f'cache_lru: {len(self.cache_lru)}, cache_hit: {self.cahce_hit}')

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

    def get_cahce_hit(self):
        return self.cache_hit

    # def search_nodes(self, query_str, threshold=0.8):
    def search_nodes(self, query_str):
        if self.verbose:
            print(f'\n#####query: {query_str}')
        # First, get the query's embedding
        query_embedding = self.get_embedding(query_str)

        # similar_embedding = self.cache_db.search(query_embedding, threshold)
        ids, distances = self.cache_db.search([query_embedding], limit=1)

        if self.verbose:
            print(f'ids: {ids}, distances: {distances}')

        id = ids[0] if len(
            ids) > 0 and distances[0] >= self.threshold else None
        # Update cache and kv based on the similar_embedding results
        if id is not None:
            if self.verbose:
                print(f'There is a similar query {id}, distance {distances[0]}')
            self.cache_lru.move_to_end(id)
            self.cache_hit += 1
        else:
            if self.verbose:
                print(f'There are no similar queries.')
            if len(self.cache_lru) >= self.capacity:
                rm_k, rm_v = self.cache_lru.popitem(last=False)
                self.cache_db.delete(rm_k)
                if self.verbose:
                    print(f'remove first element ({rm_k}) in cache_lru.')

            # TODO: parallel lock cachd_id
            self.cache_db.insert([[self.cache_id], [query_embedding]])
            self.cache_lru[self.cache_id] = self.retrieve_nodes(query_str)
            if self.verbose:
                print(f'insert query ({self.cache_id}) in cache_lru')
            id = self.cache_id
            self.cache_id += 1

        similar_nodes = self.cache_lru.get(id, [])
        if self.verbose:
            print(f'similar_nodes: {similar_nodes}')

        return similar_nodes

    def test_similar(self, query_str):
        if self.verbose:
            print(f'\n#####query: {query_str}')
        # First, get the query's embedding
        query_embedding = self.get_embedding(query_str)

        # similar_embedding = self.cache_db.search(query_embedding, threshold)
        ids, distances = self.cache_db.search([query_embedding], limit=1)

        if self.verbose:
            print(f'ids: {ids}, distances: {distances}')

        distance = distances[0] if len(ids) > 0 else 0
        id = ids[0] if len(ids) > 0 else -1
        query = self.cache_lru[id] if id >= 0 else None

        self.cache_db.insert([[self.cache_id], [query_embedding]])
        self.cache_lru[self.cache_id] = query_str
        self.cache_id += 1

        return distance, query


if __name__ == '__main__':

    def retrieve_nodes(query):
        return [query, query]

    cache = SimilarCache('test_cache', retrieve_nodes, verbose=True)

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
