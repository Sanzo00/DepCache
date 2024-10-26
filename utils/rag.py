# from utils.llm_env import LLMEnv
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
# from llama_index.core.response_synthesizers import CompactAndRefine
from utils import get_accuracy
from utils.pruning import (semantic_pruning, semantic_pruning_triplets)
# from llama_index.core.node_parser import SentenceSplitter
# from llama_index.core import Document
from data.rgb_info import get_rgb_questions_answer
from data.squad_info import get_squad_info
# from collections import Counter
import json
from database.entitiesdb import EntitiesDB
# from llama_index.core.schema import (
#     # BaseNode,
#     # MetadataMode,
#     NodeWithScore,
#     # QueryBundle,
#     TextNode,
# )
# from utils.base import get_date_now
from data.multihop_info import (
    # get_multihop_questions_answer,
    get_multihop_infer_questions_answer)

import datetime
import time
# from database.milvus import myMilvus

from utils import checkanswer
from utils.rag_env import RAGEnv
from utils.llm_env import VllmEnv
from utils.rag_env import GraphLLMEnv
from utils.rag_env import VectorLLMEnv
from utils.llm_env import EmbeddingEnv
# from utils.base import RunInfo
from utils.timer import Timer
from utils.logger import Logger
import argparse

import random
from tqdm import tqdm

random.seed(2000)


class RAG:

    def __init__(self, rag_env: RAGEnv, checkanswer=None, cache=False):
        self.is_save_results = False
        self.rag_env = rag_env

        self.checkanswer = checkanswer
        # self.run_info = RunInfo()
        # self.timer = Timer()
        self.timer = Timer(verbose=True)
        self.logger = Logger('logger', self.__class__.__name__)
        self.count = 0
        self.cache = cache

        rag_env.set_timer(self.timer)
        rag_env.set_logger(self.logger)

    def set_timer(self, timer):
        self.timer = timer

    def set_logger(self, logger):
        self.logger = logger

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass

    def retrieve(self, question):
        pass

    def query(self, question):
        pass

    def run_one(self, id, question, answer, info):

        with self.timer.timing('retrieve'):
            nodes = self.retrieve(question)

        nodes_text = [node.get_text() for node in nodes]

        with self.timer.timing('generate'):
            # response = 'None'
            response = self.rag_env.generate(query=question,
                                             nodes=nodes,
                                             mode=self.__class__.__name__)

        retrieve_sum = self.timer.get_last_time(
            'retrieve_extract_entities') + self.timer.get_last_time(
                'retrieve_clean_rel_map') + self.timer.get_last_time(
                    'retrieve_graph_postprocess') + self.timer.get_last_time(
                        'retrieve_graph_query')
        self.timer.add('retrieve_sum', retrieve_sum)

        # TODO: Sanzo: count generate time
        # generate_sum = self.timer.get_last_time('retrieve_extract_entities') + self.timer.get_last_time('retrieve_clean_rel_map') + self.timer.get_last_time('retrieve_graph_postprocess') + self.timer.get_last_time('retrieve_graph_query')
        # self.timer.add('retrieve_sum', retrieve_sum)

        self.logger.add('id', id)
        self.logger.add('question', question)
        self.logger.add('answer', answer)
        self.logger.add('response', response)

        print_text(f"{info}, quesition_{id}: {question}\n", color='blue')
        print_text(f"{info}, answer_{id}: {answer}\n", color='blue')

        if self.checkanswer:
            label = self.checkanswer(response, answer)
            print_text(f"{info}, label_{id}: {label}\n", color='blue')
            self.logger.add('label', label)

        self.logger.add('nodes_text', nodes_text)
        self.count += 1
        return response

    def save_results(self, save_file):
        # if self.is_save_results:
        #     return None
        # self.is_save_results = True

        all_info = self.logger.info_dict
        all_info.update(self.timer.duration_dict)

        results = []

        print(f'count: {self.count}')
        print(all_info.keys())
        print([len(v) for v in all_info.values()])

        for i in range(self.count):
            data_dict = {k: v[i] for k, v in all_info.items()}
            results.append(data_dict)

        # TODO (sanzo): unified for different dataset
        all_labels = [info['label'] for info in results]
        accuracy = get_accuracy(all_labels, info=self.__class__.__name__)

        # summary prefill and decode time of generation step
        prefill_times = self.logger.get_times('prefill_time')
        decode_times = self.logger.get_times('decode_time')

        # print('prefill_time:', prefill_times)
        # print('decode_time:', decode_times)

        self.timer.add_duration_list('prefill', prefill_times)
        self.timer.add_duration_list('decode', decode_times)

        timer_summmry = self.timer.summary_dict()

        global_info = {
            'accuracy': accuracy,
            'num_question': self.count,
            'backend': str(self.rag_env),
        }
        global_info.update(timer_summmry)

        results.insert(0, global_info)

        with open(save_file, 'w') as file:
            json.dump(results, file, indent=2)
        print(f"save rag result to {save_file}")

        # save_file = f'{save_file}_{get_date_now()}'
        # with open(save_file, 'w') as file:
        #     json.dump(results, file, indent=2)
        # print(f"save rag result to {save_file}")

        print(self.timer.summary())

        return results

    # def run(self, questions, answers, select=None, checkanswer=None):
    #     if select:
    #         for i in select:
    #             print(f'##### question {i}')
    #             q = questions[i]
    #             answer = answers[i]
    #             # nodes, time_info, time_info_str = self.retrieve(q)
    #             nodes = self.retrieve(q)
    #             # nodes = self.retrieve(q)
    #             response = self.synthesizer.synthesize(q, nodes).response

    #             print_text(f"quesition_{i}: {q}\n", color='green')
    #             print_text(f"answer_{i}: {answer}\n", color='green')
    #             if checkanswer:
    #                 label = checkanswer(response, answer)
    #                 print_text(f'label_{i}: {label}\n', color='green')
    #     else:
    #         for i, q in enumerate(questions):
    #             # nodes, time_info, time_info_str = self.retrieve(q)
    #             nodes = self.retrieve(q)
    #             answer = answers[i]

    #             response = self.synthesizer.synthesize(q, nodes).response

    #             print_text(f"quesition_{i}: {q}", color='green')
    #             print_text(f"answer_{i}: {answer}", color='green')
    #             if checkanswer:
    #                 label = checkanswer(response, answer)
    #                 print_text(f'label_{i}: {label}', color='green')


# class EntitiesDB:

#     def __init__(self,
#                  db_name,
#                  entities,
#                  embed_name="BAAI/bge-large-en-v1.5",
#                  overwrite=True,
#                  step=100,
#                  device='cuda:0',
#                  verbose=False):

#         self.embed_model = EmbeddingEnv(embed_name=embed_name, device=device)

#         sorted_entities = sorted(list(entities))
#         self.entities = sorted_entities

#         self.db_name = db_name

#         self.id2entity = {i: entity for i, entity in enumerate(self.entities)}

#         self.milvus_client = myMilvus()
#         self.timer = Timer(verbose=verbose)

#         create_new_db = True

#         if self.milvus_client.has_collection(db_name):
#             print(f"exist {self.milvus_client.has_collection(db_name)}")
#             print(f"count {self.milvus_client.get_vector_count(db_name)}")
#             print(f"entities {len(entities)}")

#         if entities and self.milvus_client.has_collection(
#                 db_name) and self.milvus_client.get_vector_count(
#                     db_name) == len(entities):
#             create_new_db = False
#             print(f"{db_name} is existing!")

#         # create_new_db = False

#         overwrite = overwrite or create_new_db

#         # assert not overwrite
#         # overwrite = False

#         if overwrite:
#             assert entities, 'need specify the entities when create new vector database.'

#         self.db = MilvusDB(db_name,
#                            1024,
#                            overwrite=overwrite,
#                            metric='COSINE',
#                            verbose=False)
#         if overwrite:
#             # Strong, Bounded, Eventually, Session
#             self.db.create(consistency_level="Strong")
#             self.generate_embedding_and_insert(step=step)

#         self.db.load()

#     def generate_embedding_and_insert(self, step=150, start_num=0):
#         print(
#             f'start generate emebedding for {self.db_name} and insert to database...'
#         )
#         # time.sleep(0.5)
#         n_entities = len(self.entities)
#         for i in tqdm(range(0, n_entities, step),
#                       f'insert vector to {self.db_name}'):
#             start_idx = i
#             end_idx = min(n_entities, i + step)
#             # print(start_idx, end_idx)
#             # print(start_idx, end_idx)
#             embeddings = self.get_embedding(self.entities[start_idx:end_idx])
#             ids = list(range(start_idx + start_num, end_idx + start_num))
#             self.insert(ids, embeddings)
#             assert len(ids) == len(embeddings)
#             # print(ids)
#             # if i % (step *  10) == 0:
#             #     print(f'{get_date_now()} insert {len(ids)} vectors')

#     def get_embedding(self, query):
#         with self.timer.timing('embedding_one_query'):
#             if isinstance(query, list):
#                 ret = self.embed_model.get_embeddings(query)
#             else:
#                 ret = self.embed_model.get_embedding(query)
#         return ret

#     def search(self, query_embedding, limit=3):
#         assert isinstance(query_embedding, list)
#         if not isinstance(query_embedding[0], list):
#             query_embedding = [query_embedding]

#         with self.timer.timing('search'):
#             ids, distances = self.db.search(query_embedding, limit=limit)
#         return (ids, distances)

#     def insert(self, id, query_embedding):
#         if not isinstance(id, list):
#             id = [id]
#             query_embedding = [query_embedding]

#         with self.timer.timing('search'):
#             self.db.insert([id, query_embedding])

# def get_entity_frequency_with_similary_entities(db_entities, question_entities,
#                                                 entity_db: EntitiesDB):
#     assert isinstance(db_entities, set)
#     counter = Counter()
#     for item in question_entities[:]:
#         q_entities = item['entities']
#         q_embeddings = entity_db.get_embedding(q_entities)
#         ids, distances = entity_db.search(q_embeddings)
#         similary_entities = [entity_db.id2entity[id] for id in ids]
#         entities = set(q_entities) | set(similary_entities)
#         ### test one entity
#         # for entity in q_entities:
#         #     q_embeddings = entity_db.get_embedding(entity)
#         #     ids, distances = entity_db.search(q_embeddings)
#         #     similary_entities = [entity_db.id2entity[id] for id in ids]
#         #     print(entity)
#         #     print(similary_entities)
#         #     print()
#         hit_entities = entities & db_entities
#         # print(hit_entities)
#         counter.update(hit_entities)
#     frequency = [count for _, count in counter.items()]
#     return frequency


class GraphRAG(RAG):

    def __init__(
        self,
        graph_db: NebulaDB,
        graph_env: GraphLLMEnv,
        limit=30,
        depth=2,
        pruning=None,
        embedding_match_num=10,
        checkanswer=None,
        cache=False,
    ):
        super().__init__(rag_env=graph_env,
                         checkanswer=checkanswer,
                         cache=cache)

        self.graph_env: GraphLLMEnv = graph_env
        self.db: NebulaDB = graph_db
        self.depth = depth
        self.embedding_match_num = embedding_match_num
        self.limit = 1000000 if limit == -1 else limit
        self.pruning = pruning
        # neublagraph for get_entities, get_rel_map
        self.db.set_retriever(llm_env=graph_env.generate_llm, limit=self.limit)

        self.triplet2id = self.db.triplet2id
        self.triplet_embeddings = self.db.triplet_embeddings

        from manage.cache import KGCache
        if cache:
            self.kg_cache = KGCache()

        self.entities_db: EntitiesDB = EntitiesDB(
            db_name=f'{graph_db.space_name}_entities',
            entities=self.db.entities,
            overwrite=False)

    def retrieve(self, question):
        with self.timer.timing('retrieve_extract_entities'):
            q_embeddings = self.entities_db.get_embedding(question)
            ids, distances = self.entities_db.search(
                q_embeddings, limit=self.embedding_match_num)
            # print(f'question: {question}')
            # print(f'ids: {ids}')
            # print(f'distances: {distances}')
            similary_entities = [self.entities_db.id2entity[id] for id in ids]
            # print(f"similary_entities: {similary_entities}")
            entities = similary_entities
            self.logger.add('entities', entities)

        ########################################
        # with self.timer.timing('retrieve_extract_entities'):
        #     if 'llama3' in self.graph_env.entity_llm.llm_model_name:
        #         # entities = self.graph_env.get_entities_without_synonmy_json(question)
        #         entities = self.graph_env.extract_keyword_json(question)
        #     else:
        #         # entities = self.graph_env.get_entities_without_synonmy(question)
        #         entities = self.graph_env.extract_keyword(question)
        #     # entities = self.graph_env.get_entities(question)
        #     # print(f'extract entities {len(entities)}')
        #     # entities = ["United states", "Location", "Rose revolution", "2003"]
        #     # print(f"extract entities: {entities}")

        #     q_embeddings = self.entities_db.get_embedding(entities)
        #     ids, distances = self.entities_db.search(q_embeddings, limit=2)
        #     # print(f'ids: {ids}')
        #     # print(f'distances: {ids}')
        #     similary_entities = [self.entities_db.id2entity[id] for id in ids]
        #     # print(f"similary_entities: {similary_entities}")

        #     entities = entities + similary_entities

        #     entities = list(set(entities) & self.db.entities)
        #     self.logger.add('entities', entities)
        ########################################

        print(f"extract entities (filtered): {entities}")

        query_results = {}

        if self.cache:
            entities, hit_entity_kgseqs = self.kg_cache.cache_hit(entities)
            query_results.update(hit_entity_kgseqs)
            print_text(f'cache hit entities {len(hit_entity_kgseqs)}\n',
                       color='orange')

        # with self.timer.timing('retrieve_graph_query'):
        #     rel_map = self.db.get_rel_map(entities=entities,
        #                                   depth=self.depth,
        #                                   limit=self.limit)

        # ################################
        # print_text(f'rel_map: {len(rel_map)}\n', color='red')
        # for ent in rel_map:
        #     print_text(f"{ent}: {len(rel_map[ent])}\n", color='red')
        # ################################

        with self.timer.timing('retrieve_graph_query'):
            all_rel_map = {}
            for entity in entities:
                rel_map = self.db.get_rel_map(entities=[entity],
                                              depth=self.depth,
                                              limit=self.limit)
                all_rel_map.update(rel_map)
            rel_map = all_rel_map

        ################################
        # print_text(f'rel_map: {len(rel_map)}\n', color='red')
        # for ent in rel_map:
        #     print_text(f"{ent}: {len(rel_map[ent])}\n", color='red')
        ################################

        with self.timer.timing('retrieve_clean_rel_map'):
            clean_rel_map = self.db.clean_rel_map(rel_map)

        if self.cache:
            self.kg_cache.insert(clean_rel_map)

        query_results.update(clean_rel_map)

        knowledge_sequence = self.db.get_knowledge_sequence(query_results)
        self.logger.add('knowledge_sequence', knowledge_sequence)

        # print("##############################")
        print_text(f"knowledge_sequence: {len(knowledge_sequence)}\n",
                   color='red')
        # for kgseq in knowledge_sequence[:10]:
        #     print(kgseq)
        # print("##############################")

        with self.timer.timing('retrieve_graph_postprocess'):
            if self.pruning:
                nodes = self.postprocess(question, knowledge_sequence)
            else:
                nodes = self.db.build_nodes(knowledge_sequence, rel_map)
        return nodes

    def postprocess(self, question, knowledge_sequence):
        if len(knowledge_sequence) == 0:
            return []
        if len(knowledge_sequence) <= self.pruning:
            knowledge_sequence_dict = {"pruning": knowledge_sequence}
            nodes = self.db.build_nodes(knowledge_sequence,
                                        knowledge_sequence_dict)
            return nodes

        time_postprocess = -time.time()
        # kg_triplets = self.db.kg_seqs_to_triplets(knowledge_sequence)
        # kg_triplets = [' '.join(triplet) for triplet in kg_triplets]
        # sorted_all_rel_scores = semantic_pruning_triplets(question, kg_triplets, topk=self.pruning)
        sorted_all_rel_scores = semantic_pruning(
            question,
            knowledge_sequence,
            #    clean_rel_map,
            topk=self.pruning)
        time_postprocess += time.time()

        print_text(f'kg postprocess: {time_postprocess:.3f}\n', color='red')

        pruning_knowledge_sequence = [rel for rel, _ in sorted_all_rel_scores]
        pruning_knowledge_dict = {"pruning": pruning_knowledge_sequence}

        nodes = self.db.build_nodes(pruning_knowledge_sequence,
                                    pruning_knowledge_dict)
        return nodes

    def postprocess2(self, question, knowledge_sequence):
        if len(knowledge_sequence) == 0:
            return []
        time_postprocess = -time.time()
        kg_triplets = self.db.kg_seqs_to_triplets(knowledge_sequence)
        kg_triplets = [' '.join(triplet) for triplet in kg_triplets]

        # sorted_all_rel_scores = semantic_pruning_triplets(question, kg_triplets, topk=self.pruning)

        ################ use embedding cache
        time_triplet_embedding = -time.time()
        embedding_idxs = [
            self.triplet2id[triplet] for triplet in kg_triplets
            if triplet in self.triplet2id
        ]
        print("embedding index num ", len(embedding_idxs))
        embeddings = self.triplet_embeddings[embedding_idxs]
        # print(len(embedding_idxs), embeddings.shape)
        time_triplet_embedding += time.time()
        print(f"triplet_embedding cost {time_triplet_embedding}")

        time_pruning = -time.time()
        sorted_all_rel_scores = semantic_pruning_triplets(
            question,
            kg_triplets,
            rel_embeddings=embeddings,
            topk=self.pruning)
        time_pruning += time.time()
        print(f"time_pruning cost {time_pruning}")
        ################
        time_postprocess += time.time()

        # time_kg_pruning = -time.time()
        # sorted_all_rel_scores = semantic_pruning(question,
        #                                        knowledge_sequence,
        #                                        clean_rel_map,
        #                                        topk=self.pruning)
        # time_kg_pruning += time.time()
        print_text(f'kg postprocess: {time_postprocess:.3f}\n', color='red')

        pruning_knowledge_sequence = [rel for rel, _ in sorted_all_rel_scores]
        pruning_knowledge_dict = {"pruning": pruning_knowledge_sequence}

        nodes = self.db.build_nodes(pruning_knowledge_sequence,
                                    pruning_knowledge_dict)
        return nodes


class VectorRAG(RAG):

    def __init__(
        self,
        vector_db: MilvusDB,
        vector_env: VectorLLMEnv,
        cache: False,
        checkanswer=None,
    ):
        super().__init__(rag_env=vector_env,
                         checkanswer=checkanswer,
                         cache=cache)
        self.vector_env = vector_env
        self.vector_db = vector_db

    # def retrieve(self, question, run_info=None):
    def retrieve(self, question):
        with self.timer.timing('embedding'):
            embedding = self.vector_env.get_embedding(question)

        with self.timer.timing('vector_query'):
            nodes = self.vector_db.retrieve_nodes(question, embedding)

        return nodes


class HybridRAG(RAG):

    def __init__(
        self,
        vector_rag: VectorRAG,
        graph_rag: GraphRAG,
        # llm_env: LLMEnv,
        combine_mode='AND',
        checkanswer=None,
    ):
        super().__init__(rag_env=graph_rag.rag_env, checkanswer=checkanswer)

        self.graph_rag = graph_rag
        self.vector_rag = vector_rag

        graph_rag.set_timer(self.timer)
        vector_rag.set_timer(self.timer)
        vector_rag.set_logger(self.logger)
        graph_rag.set_logger(self.logger)

        self.combine_mode = combine_mode

    def retrieve(self, question):
        vector_nodes = self.vector_rag.retrieve(question, )
        graph_nodes = self.graph_rag.retrieve(question)

        # time_combine = -time.time()
        with self.timer.timing('combine'):
            nodes = self.knowledge_conbine(vector_nodes, graph_nodes)
        # time_combine += time.time()
        # self.run_info.insert(knowledge_conbine=time_combine)

        return nodes

    def knowledge_conbine(self, vector_nodes, kg_nodes):

        vector_ids = {n.node.node_id for n in vector_nodes}
        kg_ids = {n.node.node_id for n in kg_nodes}

        all_ids = {n.node.node_id: n for n in vector_nodes}
        all_ids.update({n.node.node_id: n for n in kg_nodes})

        if self.combine_mode == "AND":
            # combine_ids = vector_ids.intersection(kg_ids)
            combine_ids = kg_ids & vector_ids
        else:
            # combine_ids = vector_ids.union(kg_ids)
            combine_ids = list(kg_ids) + list(vector_ids)

        combine_nodes = [all_ids[rid] for rid in combine_ids]

        print(
            f'vector_nodes: {len(vector_ids)}, kg_nodes: {len(kg_ids)}, all_nodes: {len(all_ids)}, combine_nodes: {len(combine_ids)}'
        )

        return combine_nodes


def run(rag: RAG, questions, answers, name='rag', num=10):
    if num == -1:
        num = len(questions)
    # for id in random.sample(range(1, 300), num):
    for id in tqdm(range(1, num), 'Processing question'):
        rag.run_one(
            id,
            questions[id],
            answers[id],
            name,
        )

    current_datetime = datetime.datetime.now()
    datetime_string = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")

    rag.save_results(f'./log/{name}-{datetime_string}.log')
    # vector_rag.save_results(f'./log/vector_rag-{datetime_string}.log')
    # hybrid_rag.save_results(f'./log/hybrid_rag-{datetime_string}.log')


def graph_query(graph_rag: GraphRAG):
    question = "What is the name of Elon Musk's new AI company?"
    entities = ['Elon musk', '2022', 'AI']

    rel_map = graph_rag.db.get_rel_map(entities=entities,
                                       depth=2,
                                       limit=1000000)

    clean_rel_map = graph_rag.db.clean_rel_map(rel_map)

    print(len(clean_rel_map))

    print(clean_rel_map.keys())

    knowledge_sequence = graph_rag.db.get_knowledge_sequence(clean_rel_map)

    print("knowledge seqs", len(knowledge_sequence))

    nodes = graph_rag.postprocess(question, knowledge_sequence)
    return nodes


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Rag Workload")

    parser.add_argument(
        "--generate",
        type=str,
        help="generate model (e.g., llama2:13b, vllm_llama2:13b)",
        default='llama2:13b')
    parser.add_argument("--cache", action='store_true', help="vllm cache")
    parser.add_argument("--entity",
                        type=str,
                        help="extract entity model (for GraphRAG)",
                        default='gemma:7b-instruct')
    parser.add_argument("--embed",
                        type=str,
                        help="embedding model",
                        default='BAAI/bge-large-en-v1.5')
    parser.add_argument("--dataset", type=str, help="dataset", default='rgb')
    parser.add_argument("--num", type=int, help="number question", default=20)
    parser.add_argument("--pruning", type=int, help="", default=30)

    args = parser.parse_args()
    print(args)

    # from utils import read_json, file_exist, save_to_json
    # entities_file = f'/home/yuanh/rag-cache/data/triplets/wikidata5m2_entities.json'

    # entities = read_json(entities_file)
    # # entities = entities[:20000]
    # # half = len(entities) // 2
    # # entities = entities[:half]
    # entities_db : EntitiesDB = EntitiesDB(db_name=f'wikidata5m2_entities', entities=entities, overwrite=True, step=180, device="cuda:0")

    # # entities = entities[half:]
    # # entities_db : EntitiesDB = EntitiesDB(db_name=f'wikidata5m2_entities', entities=entities, overwrite=False, step=180, device="cuda:1")
    # # entities_db.generate_embedding_and_insert(step=180, start_num=half)
    # exit(0)

    # entity_llm = OllamaEnv(llm_model_name=args.entity, port=11434)

    if 'vllm' in args.generate:
        generate_llm = VllmEnv(
            llm_model_name=args.generate,
            tensor_parallel=1,
            memory_utilization=0.8,
            enable_reuse=args.cache,
            #    enable_prefix=args.cache,
        )
    else:
        generate_llm = OllamaEnv(llm_model_name=args.generate, port=11434)

    # if args.entity == args.generate or 'vllm' in args.generate:
    if args.entity == args.generate:
        entity_llm = generate_llm
    else:
        # assert 'vllm' not in args.entity
        entity_llm = OllamaEnv(llm_model_name=args.entity, port=11434)

    embed_model = EmbeddingEnv(embed_name=args.embed,
                               embed_batch_size=20,
                               device='cuda:1')

    print("generate_llm", generate_llm)
    print("entity_llm", entity_llm)
    print("embed_model", embed_model)

    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)

    db_name = 'rgb'
    db_name = 'fb15k'
    db_name = 'wikidata5m2'
    db_name = 'multihop'
    graph_db = NebulaDB(db_name)
    pruning = args.pruning
    graph_rag = GraphRAG(graph_db=graph_db,
                         graph_env=graph_env,
                         limit=60,
                         pruning=pruning,
                         checkanswer=checkanswer)

    # graph_query(graph_rag)
    # exit(0)

    questions, answers = get_rgb_questions_answer()
    _, questions, answers = get_squad_info(name='dev', num=1)

    # questions, answers = get_multihop_questions_answer()
    questions, answers = get_multihop_infer_questions_answer()

    # questions = [q for qs in questions for q in qs]
    # answers = [[q] for qq in answers for q in qq]

    run(graph_rag,
        questions,
        answers,
        f'graph_rag_{args.generate}',
        num=args.num)

    # vector_env = VectorLLMEnv(generate_llm=generate_llm,
    #                           embed_model=embed_model)

    # vector_db = MilvusDB(db_name, embed_model.dim, store=True, retriever=True)
    # vector_rag = VectorRAG(vector_db=vector_db,
    #                        vector_env=vector_env,
    #                        checkanswer=checkanswer)

    # run(vector_rag, 'vector_rag')

    # hybrid_rag = HybridRAG(vector_rag=vector_rag,
    #                        graph_rag=graph_rag,
    #                        combine_mode='OR',
    #                        checkanswer=checkanswer)
    # run(hybrid_rag, 'hybrid_rag')
