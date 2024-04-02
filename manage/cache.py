from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from collections import OrderedDict
from llama_index.core.utils import print_text


class Cache:

    def __init__(self, capacity=100):
        # store the query result, key: query_id, value: nodes(vector) or rel_map(kg)
        self.cache = OrderedDict()
        self.hit = 0
        self.size = 0
        self.id = 0
        self.capacity = capacity

    def pop(self):
        k, v = self.cache.popitem(last=False)
        return k, v

    def insert(self, id, nodes):
        ret = None
        if self.size >= self.capacity:
            ret = self.pop()
        self.cache[id] = nodes
        return ret

    # lru update
    def update(self, id):
        self.cache.move_to_end(id)
        self.hit += 1
        return self.cache.get(id, [])

    def info(self):
        pass

    def get(self):
        pass

    def cache_miss(self):
        pass


class VectorCache(Cache):

    def __init__(self,
                 vector_db_name,
                 dim=1024,
                 cache_name='cache_vector',
                 verbose=False,
                 threshold=0.9,
                 capacity=100):
        super().__init__(capacity=capacity)
        self.db_name = cache_name
        self.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-large-en-v1.5")
        self.embed_dim = 1024
        self.verbose = verbose
        # maping the query_id to embedding
        self.cache_index = MilvusDB(self.db_name,
                                    self.embed_dim,
                                    overwrite=True,
                                    metric='COSINE',
                                    verbose=verbose)
        self.cache_index.create()
        self.threshold = threshold

        # use to query the nodes from vector database
        self.vector_db = MilvusDB(vector_db_name,
                                  dim,
                                  overwrite=False,
                                  store=True,
                                  verbose=verbose,
                                  retriever=True)
        self.info()

    def info(self):
        print(
            f'cache_info: hit {self.hit}, size {self.size}, id {self.id}, capacity {self.capacity}'
        )

    def get_embedding(self, query):
        return self.embed_model.get_text_embedding(query)

    def cache_miss(self, query, query_embedding):
        if self.verbose:
            print(f'vector cache miss.')

        # # for test
        # nodes = [query, query]

        nodes = self.vector_db.retrieve_nodes(query, query_embedding)

        ret = self.insert(self.id, nodes)

        # TODO: implement delete in milvus
        if ret:
            # self.cache_index.delete(ret[0])
            raise NotImplementedError

        self.cache_index.insert([[self.id], [query_embedding]])

        if self.verbose:
            print(f'insert query ({self.id}, {query}) in vector cache')

        self.id += 1

    def get(self, query_embedding):
        ids, distances = self.cache_index.search([query_embedding], limit=1)
        assert len(ids) == len(distances)

        if self.verbose:
            print(f'ids: {ids}, distances: {distances}')

        if len(ids) == 0 or distances[0] < self.threshold:
            return []

        id, distance = ids[0], distances[0]
        if self.verbose:
            print(f'There is a similar query {id}, distance {distance}')

        nodes = self.update(id)

        if self.verbose:
            print(f'similar_nodes: {nodes}')
        return nodes


class KGCache(Cache):

    def __init__(self,
                 kg_db_name,
                 verbose=False,
                 capacity=100,
                 depth=2,
                 limit=30):
        super().__init__(capacity=capacity)
        self.db_name = kg_db_name
        self.kg_db = NebulaDB(kg_db_name)
        self.depth = depth
        self.limit = limit
        self.verbose = verbose

        self.synonyms_map = {}
        self.kg_seq_cache = {}

        self.info()

    def info(self):
        print_text(
            f'KGCache INFO: hit {self.hit}, size {self.size}, capacity {self.capacity}\nsynonyms_map: {self.synonyms_map}\n',
            color='red')

    def build_nodes(self, rel_maps):
        # all_rel_map = {}
        # for rel in rel_maps:
        #     all_rel_map.update(rel)
        kg_seqs = self.kg_db.get_knowledge_sequence(rel_maps)
        nodes = self.kg_db.build_nodes(rel_maps, kg_seqs)

        if self.verbose:
            print(f'rel_maps: {len(rel_maps)}')
            print(f'kg_seqs: {len(kg_seqs)}')
            print_text(f"\nnodes: {nodes}\n", color='blue')

        return nodes

    def get(self, entities):
        filter_entities = []
        cache_results = {}
        for entity in entities:
            if entity in self.synonyms_map:
                key = self.synonyms_map[entity]
                value = self.update(key)
                cache_results[key] = value
            else:
                filter_entities.append(entity)

        if self.verbose:
            print(f'get entities: {entities}')
            print(f'filter_entities: {filter_entities}')
            print(f'cache_results: {cache_results}')
            print(f'cache_results: {cache_results.keys()}')

        return (filter_entities, cache_results)

    def cache_miss(self, entities):
        rel_map = self.kg_db.get_rel_map(entities=entities,
                                         depth=self.depth,
                                         limit=self.limit)
        clean_rel_map = self.kg_db.clean_rel_map(rel_map)

        if self.verbose:
            print(f'cache miss (entities): {entities}')
            print(f'cache miss (rel_map): {clean_rel_map}')
            print(f'cache miss (rel_map): {clean_rel_map.keys()}')

        for k, v in clean_rel_map.items():
            self.insert(k, v)

        for k in set(entities) - set(clean_rel_map.keys()):
            self.insert(k, {})

        # self.update_synonyms_map(clean_rel_map.keys())
        self.update_synonyms_map(entities)

        return clean_rel_map

    # TODO async
    def update_synonyms_map(self, words):
        for word in words:
            synonyms = self.generate_synonyms(word)
            for syn in synonyms:
                self.synonyms_map[syn] = word

    # TODO: small model
    def generate_synonyms(self, word):
        # raise NotImplementedError

        raise NotImplementedError
        # # for test
        # synonyms = [word, word+'1', word+'2']

        if self.verbose:
            print(f'synonyms: word => {synonyms}')

        return synonyms

    # TODO: small model
    def extract_keyword(self, query_str):
        # use small nlp model or use llm
        raise NotImplementedError

        # for test
        # return query_str.split(' ')


class KnowledgeManagement:

    def __init__(self,
                 db_name,
                 retrieve_nodes,
                 capacity=10000,
                 verbose=False,
                 similar_threshhold=0.8):

        self.db_name = db_name
        self.vector_cache = VectorCache(db_name,
                                        threshold=similar_threshhold,
                                        capacity=capacity)

        # cache kg query result
        self.kg_cache = KGCache(db_name)

        self.capacity = capacity
        self.verbose = verbose
        self.retrieve_nodes = retrieve_nodes
        self.vector_cache_hit = 0
        self.threshold = similar_threshhold

        self.synonyms_map = {}
        self.kg_lru = OrderedDict()

    def query_analysis(self, query_str):

        # vector analysis
        query_embedding = self.get_embedding(query_str)
        vector_nodes = self.vector_cache.get(query_embedding)

        # vector cache miss
        if len(vector_nodes) == 0:
            vector_nodes = self.vector_cache.cache_miss(
                query_str, query_embedding)

        # extract keyword
        keywords = self.kg_cache.extract_keyword(query_str)
        filter_keyword, rel_maps = self.kg_cache.get(keywords)

        if len(filter_keyword) > 0:
            clean_rel_map = self.kg_cache.cache_miss(filter_keyword)
            rel_maps.update(clean_rel_map)

        kg_nodes = self.kg_cache.build_nodes(rel_maps)

        return vector_nodes, kg_nodes


def test_vector_cache():
    from utils.llm_env import OllamaEnv
    llm_env = OllamaEnv(llm_mode_name='llama2:7b', timeout=200)

    vector_cache = VectorCache('test', verbose=True)

    query_list = ["hello world", "hello 123", 'good bye', 'hello world']

    for query in query_list:
        embedding = vector_cache.get_embedding(query)
        ret = vector_cache.get(embedding)
        if len(ret) == 0:
            vector_cache.cache_miss(query, embedding)


def test_kg_cache():
    kg_cache = KGCache('test', verbose=True)
    query_list = ["tell me about James", "Tell me about Lebron James"]
    for query in query_list:
        entities = kg_cache.extract_keyword(query)
        filter_entities, rel_maps = kg_cache.get(entities)
        # print(f'filter_entitles: {filter_entities}')
        if len(filter_entities) > 0:
            search_rel_maps = kg_cache.cache_miss(filter_entities)
            rel_maps.update(search_rel_maps)
        kg_cache.info()


if __name__ == '__main__':

    # test_vector_cache()
    test_kg_cache()
