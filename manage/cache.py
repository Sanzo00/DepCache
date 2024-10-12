from database.milvus import MilvusDB
# from database.nebulagraph import NebulaDB
from utils.llm_env import EmbeddingEnv
from collections import OrderedDict
from llama_index.core.utils import print_text
import time
# from ollama._client import (
#     Client,
#     # AsyncClient
# )
from utils.llm_env import OllamaEnv
# from llama_index.core import (
#     Settings, )
from utils.timer import Timer
# from utils.rag_env import GraphLLMEnv


class Cache:

    def __init__(self, capacity=10000):
        # store the query result, key: quer vy_id, value: nodes(vector) or rel_map(kg)
        self.cache = OrderedDict()
        self.hit = 0
        self.miss = 0
        self.size = 0
        self.capacity = capacity
        self.timer = Timer()

    def pop(self):
        k, v = self.cache.popitem(last=False)
        self.size -= 1
        return k, v

    def insert(self, key, value):
        ret = None
        if self.size >= self.capacity:
            ret = self.pop()
        self.cache[key] = value
        self.miss += 1
        self.size += 1
        return ret

    def update(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hit += 1
        return self.cache.get(key, None)

    def info(self):
        return {
            'size': self.size,
            'capacity': self.capacity,
            'hit': self.hit,
            'miss': self.miss
        }

    def get(self, key):
        return self.cache.get(key, None)

    def cache_miss(self):
        pass

    def cache_hit_rate(self):
        total_requests = self.hit + self.miss
        return self.hit / total_requests if total_requests > 0 else 0


class EmbedCache:

    def __init__(self,
                 db_name='EmbedCache',
                 embed_name="BAAI/bge-large-en-v1.5",
                 verbose=False):
        self.embed_model = EmbeddingEnv(embed_name=embed_name)
        self.cache = MilvusDB(db_name,
                              1024,
                              overwrite=True,
                              metric='COSINE',
                              verbose=False)
        # Strong, Bounded, Eventually, Session
        self.cache.create(consistency_level="Session")
        self.verbose = verbose
        self.timer = Timer()

    def get_embedding(self, query):
        with self.timer.timing('embedding'):
            ret = self.embed_model.get_embedding(query)

        # time_cost = -time.time()
        # ret = self.embed_model.get_embedding(query)
        # time_cost += time.time()
        # if self.verbose:
        #     print(f"EmbedCache embedding cost {time_cost:.3f}s.")
        return ret

    def search(self, query_embedding, limit=3):
        with self.timer.timing('search'):
            ids, distances = self.cache.search([query_embedding], limit=limit)
        # time_cost = -time.time()
        # ids, distances = self.cache.search([query_embedding], limit=limit)
        # time_cost += time.time()
        # if self.verbose:
        #     print(f"EmbedCache search embedding cost {time_cost:.3f}s.")
        return (ids, distances)

    def insert(self, id, query_embedding):
        with self.timer.timing('search'):
            self.cache.insert([[id], [query_embedding]])

        # time_cost = -time.time()
        # self.cache.insert([[id], [query_embedding]])
        # time_cost += time.time()
        # if self.verbose:
        #     print(f"EmbedCache insert embedding cost {time_cost:.3f}s.")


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
        self.embed_model = EmbeddingEnv(embed_name="BAAI/bge-large-en-v1.5")
        self.embed_dim = 1024
        self.verbose = verbose
        # mapping the query_id to embedding
        self.cache_index = MilvusDB(self.db_name,
                                    self.embed_dim,
                                    overwrite=True,
                                    metric='COSINE',
                                    verbose=verbose)
        self.cache_index.create()
        self.threshold = threshold

        # use to query the nodes from vector database
        self.vector_db_name = vector_db_name
        self.vector_db = MilvusDB(vector_db_name,
                                  dim,
                                  overwrite=False,
                                  store=True,
                                  verbose=verbose,
                                  retriever=True)
        self.info()

    def info(self):
        print(
            f'cache_info: cache_hit_rate {self.cache_hit_rate():.3f}, hit {self.hit}, miss {self.miss}, size {self.size}, id {self.id}, capacity {self.capacity}'
        )

    def get_embedding(self, query):
        return self.embed_model.get_embedding(query)

    def cache_miss(self, query, query_embedding):
        if self.verbose:
            print('vector cache miss.')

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
        return nodes

    def get(self, query_embedding):
        return self.get_with_threshold(self, query_embedding, self.threshold)

    def get_with_threshold(self, query_embedding, threshold):
        ids, distances = self.cache_index.search([query_embedding], limit=1)
        assert len(ids) == len(distances)

        if self.verbose:
            print(f'ids: {ids}, distances: {distances}')

        if len(ids) == 0 or distances[0] < threshold:
            return []

        id, distance = ids[0], distances[0]
        if self.verbose:
            print(f'There is a similar query {id}, distance {distance}')

        nodes = self.update(id)

        if self.verbose:
            print(f'similar_nodes: {nodes}')
        return nodes


class KGCache(Cache):

    def __init__(
        self,
        #  kg_db_name,
        #  verbose=False,
        capacity=1000,
        #  depth=2,
        #  limit=30,
        #  graph_env=None,
        #  small_model='gemma:2b',
        #  small_model_host='http://localhost:11436'
    ):
        # cache: (entity, kg_seqs)
        super().__init__(capacity=capacity)
        # self.db_name = kg_db_name
        # self.kg_db : NebulaDB = NebulaDB(kg_db_name)
        # self.depth = depth
        # self.limit = limit
        # self.verbose = verbose
        # self.synonyms_map = {}

        self.cache_entities = set()
        self.entity_kgseqs = {}

        self.info()
        # self.graph_env: GraphLLMEnv = graph_env
        # self.small_model = small_model
        # self.ollama_client = Client(host=small_model_host)
        # self.keyword_llm = Settings.llm

    def cache_hit(self, entities):
        hit_entities = set(entities) & self.cache_entities
        miss_entities = set(entities) - self.cache_entities
        hit_entity_kgseqs = {
            entity: self.entity_kgseqs[entity]
            for entity in hit_entities
        }
        return miss_entities, hit_entity_kgseqs

    def insert(self, entity_kgseqs):
        if len(entity_kgseqs) > 0:
            entities = entity_kgseqs.keys()
            self.cache_entities.update(entities)
            self.entity_kgseqs.update(entity_kgseqs)

    def info(self):
        print_text(
            f'KGCache INFO: cache_hit_rate {self.cache_hit_rate():.3f}, hit {self.hit}, miss {self.miss}, size {self.size}, capacity {self.capacity}\n',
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

    def get_entities(self, question):
        with self.timer.timing('extract_entities'):
            entities = self.graph_env.get_entities_without_synonmy(question)
            # entities = self.graph_env.get_entities(question)
        return entities

    def graph_query(self, entities):
        with self.timer.timing('graph_query'):
            rel_map = self.db.get_rel_map(entities=entities,
                                          depth=self.depth,
                                          limit=self.limit)

        with self.timer.timing('clean_rel_map'):
            clean_rel_map = self.db.clean_rel_map(rel_map)
        return clean_rel_map

    def retrieve(self, question):

        entities = self.get_entities(question)

        if len(entities) == 0:
            return []

        graph_query_results = self.graph_query(entities)

        knowledge_sequence = self.db.get_knowledge_sequence(
            graph_query_results)

        if len(knowledge_sequence) == 0:
            return []

        assert False
        clean_rel_map = None
        rel_map = None

        with self.timer.timing('graph_postprocess'):

            if self.pruning:
                nodes = self.postprocess(question, knowledge_sequence,
                                         clean_rel_map)
            else:
                nodes = self.db.build_nodes(knowledge_sequence, rel_map)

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

    # def get_entities(self, query):
    #     return self.kg_db.get_entities(query)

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
        self.insert_synonyms_map(entities)
        # self.update_synonyms_map(entities)

        return clean_rel_map

    def small_llm(self, model_name, client, prompt):
        start_time = time.time()
        # ret = ollama.generate(model=model_name, prompt=prompt)
        ret = client.generate(model=model_name, prompt=prompt)
        end_time = time.time()

        if self.verbose:
            print_text(prompt + '\n', color='yellow')
            print_text(ret['response'] + '\n', color='green')
            print(f'llm cost {end_time - start_time}')

        return ret['response']

    # TODO async
    def update_synonyms_map(self, words):
        for word in words:
            synonyms = self.generate_synonyms(word)
            for syn in synonyms:
                self.synonyms_map[syn] = word

    def insert_synonyms_map(self, words):
        for word in words:
            self.synonyms_map[word] = word

    def generate_synonyms(self, keyword, max_synonyms=5):
        synonym_prompt = (
            f"A keyword is provided below. Generate up to {max_synonyms} synonyms for the keyword, "
            "considering possible cases of capitalization, pluralization, common expressions, etc.\n"
            "Note, the result following comma-separated format: 'SYNONYMS: <synonyms>\n"
            "------------\n"
            "Example:\n"
            "keyword: Lebron James\n"
            "SYNONYMS: LeBron James, King James, LBJ, The Chosen One, The Akron Hammer\n"
            "------------\n"
            f"keyword: {keyword}\n")

        ret = self.small_llm(self.small_model, self.ollama_client,
                             synonym_prompt)
        # ret = self.keyword_llm.complete(synonym_prompt).text

        idx = ret.upper().find('SYNONYMS: ') + len('SYNONYMS: ')

        response = ret[idx:].strip()

        if '\n' in response:
            response = response[:response.index('\n')]
            print('n in response', response)

        synonyms = set(map(str.capitalize, response.split(', ')))

        # if self.verbose:
        #     print(f'synonyms: {keyword} => {synonyms}')
        print(f'synonyms: {keyword} => {synonyms}')

        return synonyms

    def extract_keyword(self, question, max_keywords=5):
        # for test
        # return query_str.split(' ')

        # use small nlp model or use llm
        keyword_prompt = (
            f"A question is provided below. Given the question, extract up to {max_keywords} "
            "keywords from the text. Focus on extracting the keywords that we can use "
            "to best lookup answers to the question. Avoid stopwords.\n"
            "Note, only response the results, and result should be in the following comma-separated format: 'KEYWORDS: <keywords>\n"
            # "------------\n"
            # "Example:\n"
            # "question: Please compare Jordan and James\n"
            # "KEYWORDS: Jordan, James, compare\n"
            # "------------\n"
            f"question: {question}\n")

        # ret = self.small_llm(self.keyword_model, self.ollama_keyword_client, keyword_prompt)
        ret = self.keyword_llm.complete(keyword_prompt).text
        # print(ret)
        # print(type(ret))
        idx = ret.upper().find('KEYWORDS: ') + len('keywords: ')

        response = ret[idx:].strip()

        if '\n' in response:
            response = response[:response.index('\n')]
            print('n in response', response)

        keywords = set(map(str.capitalize, response.split(', ')))

        # if self.verbose:
        #     print(f'question: {question}, keywords: {keywords}')
        print(f'question: {question}, keywords: {keywords}')

        return keywords


class KnowledgeManagement:

    def __init__(self,
                 db_name,
                 capacity=10000,
                 verbose=False,
                 keyword_model='llama2:70b',
                 similar_threshhold=0.8):

        self.db_name = db_name
        self.vector_cache = VectorCache(db_name,
                                        threshold=similar_threshhold,
                                        capacity=capacity,
                                        verbose=verbose)

        # cache kg query result
        self.kg_cache = KGCache(
            db_name,
            verbose=verbose,
            capacity=capacity,
            # keyword_model=keyword_model
        )
        self.timer = Timer()

        # self.capacity = capacity
        # self.vector_cache_hit = 0
        # self.threshold = similar_threshhold

        # self.synonyms_map = {}
        # self.kg_lru = OrderedDict()

    def info(self):
        self.vector_cache.info()
        self.kg_cache.info()

    def vector_query_analysis(self, query_str):
        # vector analysis
        vector_embedding_time = -time.time()
        query_embedding = self.vector_cache.get_embedding(query_str)
        vector_embedding_time += time.time()

        vector_search_time = -time.time()
        # vector_nodes = self.vector_cache.get(query_embedding)
        vector_nodes = []
        vector_search_time += time.time()

        # vector cache miss
        vector_cache_miss_time = -time.time()
        if len(vector_nodes) == 0:
            vector_nodes = self.vector_cache.cache_miss(
                query_str, query_embedding)
        vector_cache_miss_time += time.time()

        all_vector_time = vector_embedding_time + vector_search_time + vector_cache_miss_time

        print_text(
            f'vector cost {all_vector_time:.3f}, embedding {vector_embedding_time:.3f}, search {vector_search_time:.3f}, cache_miss {vector_cache_miss_time:.3f}\n',
            color='green')

        return vector_nodes

    def graph_query_analysis(self, query_str):
        with self.timer.timing('extract_entities'):
            entities = self.kg_cache.get_entities(query_str)
            print("entities", entities)

        # kg_extract_time = -time.time()
        # synonmys = self.kg_cache.get_entities(query_str)
        # synonmys = list(map(str.capitalize, synonmys))
        # kg_extract_time += time.time()
        synonmys = None

        print_text(f'get_entities query: {query_str}\nsynonmys: {synonmys}\n',
                   color='red')

        kg_search_time = -time.time()
        filter_keyword, rel_maps = self.kg_cache.get(synonmys)
        kg_search_time += time.time()
        print_text(f'search_nodes_cache: {len(rel_maps)}\n', color='red')
        print_text(
            f'serarch cache, cost {kg_search_time:.9f} miss {len(filter_keyword)}, all {len(synonmys)}\n',
            color='red')

        kg_cache_miss_time = -time.time()
        if len(filter_keyword) > 0:
            clean_rel_map = self.kg_cache.cache_miss(filter_keyword)
            print_text(f'search_nodes_cache_miss: {len(clean_rel_map)}\n',
                       color='red')
            rel_maps.update(clean_rel_map)
        kg_cache_miss_time += time.time()

        kg_build_node_time = -time.time()
        kg_nodes = self.kg_cache.build_nodes(rel_maps)
        kg_build_node_time += time.time()

        # all_kg_time = kg_extract_time + kg_search_time + kg_cache_miss_time + kg_build_node_time
        # print_text(
        #     f'kg cost {all_kg_time:.3f}, keyword {kg_extract_time:.3f}, search {kg_search_time:.6f}, cache_miss {kg_cache_miss_time:.3f}, buld_node {kg_build_node_time:.3f}\n',
        #     color='green')

        return kg_nodes

    def query_analysis(self, query_str):

        vector_nodes = self.vector_query_analysis(query_str)
        kg_nodes = self.graph_query_analysis(query_str)

        return vector_nodes, kg_nodes


def test_vector_cache():
    from utils.llm_env import OllamaEnv
    OllamaEnv(llm_mode_name='llama2:7b', timeout=200)

    vector_cache = VectorCache('test', verbose=True)

    query_list = ["hello world", "hello 123", 'good bye', 'hello world']

    for query in query_list:
        embedding = vector_cache.get_embedding(query)
        ret = vector_cache.get(embedding)
        if len(ret) == 0:
            vector_cache.cache_miss(query, embedding)


def test_embedding_cache():
    # from utils.llm_env import OllamaEnv
    # OllamaEnv(llm_mode_name='llama2:7b', timeout=200)

    vector_cache = EmbedCache(verbose=True)

    query_list = ["hello world", "hello 123", 'good bye', 'hello world']

    for i, query in enumerate(query_list):
        embedding = vector_cache.get_embedding(query)
        ret = vector_cache.search(embedding, limit=2)
        print(ret)
        vector_cache.insert(id=i, query_embedding=embedding)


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


def test_keyword_synonyms():
    OllamaEnv(llm_mode_name='llama2:70b')

    kg_cache = KGCache('test', True)

    question_list = [
        "tell me about and Sanzo James and Sanzo Jordan.",
        "TAIPEI: At least nine people were killed and more than 800 injured Wednesday (Apr 3) by a powerful earthquake in Taiwan that damaged dozens of buildings and prompted tsunami warnings that extended to Japan and the Philippines before being lifted."
    ]

    for question in question_list:
        keywords = kg_cache.extract_keyword(question=question)
        for keyword in keywords:
            kg_cache.generate_synonyms(keyword)


def test_keyword_multi_synonyms():
    OllamaEnv(llm_mode_name='llama2:70b')

    kg_cache = KGCache('test', True)

    question_list = [
        "tell me about and Sanzo James and Sanzo Jordan.",
        "TAIPEI: At least nine people were killed and more than 800 injured Wednesday (Apr 3) by a powerful earthquake in Taiwan that damaged dozens of buildings and prompted tsunami warnings that extended to Japan and the Philippines before being lifted."
    ]

    for question in question_list:
        # keywords = kg_cache.extract_keyword(question=question)
        # kg_cache.generate_multi_synonyms(keywords)

        synonmys = kg_cache.get_entities(question)
        print(question, synonmys)


def test_get_relmap():
    kg_cache = KGCache('test', True)

    entities = ['Lebron James']
    rel_map = kg_cache.kg_db.get_rel_map(entities=entities, depth=2, limit=30)
    print(f'entities: {entities}\nrel_map: {rel_map}\n')

    entities = ['Lebron james']
    rel_map = kg_cache.kg_db.get_rel_map(entities=entities, depth=2, limit=30)
    print(f'entities: {entities}\nrel_map: {rel_map}\n')


if __name__ == '__main__':

    model_name = 'llama2:7b'
    model_name = 'gemma:2b'

    # test_keyword_synonyms()
    # test_keyword_multi_synonyms()
    # test_vector_cache()
    test_embedding_cache()
    # test_get_relmap()
    # test_kg_cache()

    # print(ret.response)
