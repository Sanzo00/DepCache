from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from collections import OrderedDict
from llama_index.core.utils import print_text
import time
from ollama._client import (
    Client,
    # AsyncClient
)


class Cache:

    def __init__(self, capacity=100):
        # store the query result, key: query_id, value: nodes(vector) or rel_map(kg)
        self.cache = OrderedDict()
        self.hit = 0
        self.miss = 0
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
        self.miss += 1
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

    def cache_hit_rate(self):
        return self.hit / (self.miss + self.hit) if self.hit > 0 else 0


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
        return self.embed_model.get_text_embedding(query)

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
                 limit=30,
                 small_model='gemma:2b',
                 small_model_host='http://localhost:11436'):
        super().__init__(capacity=capacity)
        self.db_name = kg_db_name
        self.kg_db = NebulaDB(kg_db_name)
        self.depth = depth
        self.limit = limit
        self.verbose = verbose

        self.synonyms_map = {}
        self.kg_seq_cache = {}

        self.info()

        self.ollama_client = Client(host=small_model_host)
        self.small_model = small_model
        # self.small_llm_model = OllamaEnv(llm_embed_name="llama2:7b", llm_embed_name=None)

    def info(self):
        print_text(
            f'KGCache INFO: cache_hit_rate {self.cache_hit_rate():.3f}, hit {self.hit}, miss {self.miss}, size {self.size}, capacity {self.capacity}\nsynonyms_map: {self.synonyms_map}\n',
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

    def small_llm(self, model_name, prompt):
        start_time = time.time()
        # ret = ollama.generate(model=model_name, prompt=prompt)
        ret = self.ollama_client.generate(model=model_name, prompt=prompt)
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

        ret = self.small_llm(self.small_model, synonym_prompt)
        idx = ret.upper().find('SYNONYMS: ') + len('SYNONYMS: ')

        response = ret[idx:].strip()

        if '\n' in response:
            response = response[:response.index('\n')]
            print('n in response', response)

        synonyms = set(map(str.capitalize, response.split(', ')))
        synonyms.add(keyword)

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

        ret = self.small_llm(self.small_model, keyword_prompt)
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
                 similar_threshhold=0.8):

        self.db_name = db_name
        self.vector_cache = VectorCache(db_name,
                                        threshold=similar_threshhold,
                                        capacity=capacity,
                                        verbose=verbose)

        # cache kg query result
        self.kg_cache = KGCache(db_name, verbose=verbose, capacity=capacity)

        # self.capacity = capacity
        # self.vector_cache_hit = 0
        # self.threshold = similar_threshhold

        # self.synonyms_map = {}
        # self.kg_lru = OrderedDict()

    def info(self):
        self.vector_cache.info()
        self.kg_cache.info()

    def query_analysis(self, query_str):

        # vector analysis

        vector_embedding_time = -time.time()
        query_embedding = self.vector_cache.get_embedding(query_str)
        vector_embedding_time += time.time()

        vector_search_time = -time.time()
        vector_nodes = self.vector_cache.get(query_embedding)
        vector_search_time += time.time()

        # vector cache miss
        vector_cache_miss_time = -time.time()
        if len(vector_nodes) == 0:
            vector_nodes = self.vector_cache.cache_miss(
                query_str, query_embedding)
        vector_cache_miss_time += time.time()

        # extract keyword
        kg_extract_keyword_time = -time.time()
        keywords = self.kg_cache.extract_keyword(query_str)
        kg_extract_keyword_time += time.time()

        kg_search_time = -time.time()
        filter_keyword, rel_maps = self.kg_cache.get(keywords)
        kg_search_time += time.time()

        kg_cache_miss_time = -time.time()
        if len(filter_keyword) > 0:
            clean_rel_map = self.kg_cache.cache_miss(filter_keyword)
            rel_maps.update(clean_rel_map)
        kg_cache_miss_time += time.time()

        kg_build_node_time = -time.time()
        kg_nodes = self.kg_cache.build_nodes(rel_maps)
        kg_build_node_time += time.time()

        # if self.verbose:
        all_vector_time = vector_embedding_time + vector_search_time + vector_cache_miss_time

        print_text(
            f'vector cost {all_vector_time:.3f}, embedding {vector_embedding_time:.3f}, search {vector_search_time:.3f}, cache_miss {vector_cache_miss_time:.3f}\n',
            color='green')

        all_kg_time = kg_extract_keyword_time + kg_search_time + kg_cache_miss_time + kg_build_node_time
        print_text(
            f'kg cost {all_kg_time:.3f}, keyword {kg_extract_keyword_time:.3f}, search {kg_search_time:.3f}, cache_miss {kg_cache_miss_time:.3f}, buld_node {kg_build_node_time:.3f}\n',
            color='green')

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
    kg_cache = KGCache('test', True)

    question_list = [
        "tell me about and Sanzo James and Sanzo Jordan.",
        "TAIPEI: At least nine people were killed and more than 800 injured Wednesday (Apr 3) by a powerful earthquake in Taiwan that damaged dozens of buildings and prompted tsunami warnings that extended to Japan and the Philippines before being lifted."
    ]

    for question in question_list:
        keywords = kg_cache.extract_keyword(question=question)
        for keyword in keywords:
            kg_cache.generate_synonyms(keyword)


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
    # test_vector_cache()
    # test_get_relmap()
    # test_kg_cache()
