# from utils.llm_env import LLMEnv
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
# from llama_index.core.response_synthesizers import CompactAndRefine
from utils.pruning import simple_pruning
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Document
from data.rgb_info import get_rgb_questions_answer
import json
from llama_index.core.schema import (
    # BaseNode,
    # MetadataMode,
    NodeWithScore,
    # QueryBundle,
    TextNode,
)

import datetime
import time

from data.rgb_info import checkanswer
from utils.llm_env import RAGEnv
from utils.llm_env import VllmEnv
from utils.llm_env import GraphLLMEnv
from utils.llm_env import VectorLLMEnv
from utils.llm_env import EmbeddingEnv
from utils.base import RunInfo


class RAG:

    def __init__(self, rag_env: RAGEnv, checkanswer=None):
        self.is_save_results = False
        self.rag_env = rag_env

        self.checkanswer = checkanswer
        self.run_info = RunInfo()
        self.count = 0

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass

    def retrieve(self, question):
        pass

    def query(self, question):
        pass

    def run_one(self, id, question, answer, info):

        time_retrieve = -time.time()
        nodes = self.retrieve(question)
        time_retrieve += time.time()

        nodes_text = [node.get_text() for node in nodes]

        time_llm = -time.time()
        response = self.rag_env.generate(query=question,
                                         nodes=nodes,
                                         mode=self.__class__.__name__)
        time_llm += time.time()

        run_time = time_retrieve + time_llm

        self.run_info.insert(
            retrieve=time_retrieve,
            generate=time_llm,
            run_time=run_time,
            id=id,
            question=question,
            answer=answer,
            response=response,
        )

        generate_run_info = self.rag_env.get_generate_time()
        self.run_info.update(generate_run_info)
        self.rag_env.clear_generate_time()

        print_text(f"{info}, quesition_{id}: {question}\n", color='blue')
        print_text(f"{info}, answer_{id}: {answer}\n", color='blue')

        if self.checkanswer:
            label = self.checkanswer(response, answer)
            print_text(f"{info}, label_{id}: {label}\n", color='blue')
            self.run_info.insert(label=label)

        self.run_info.insert(nodes_text=nodes_text)

        self.count += 1

        return response

    def save_results(self, save_file):
        if self.is_save_results:
            return None
        self.is_save_results = True

        # self.all_run_info.update(self.llm_env.all_run_info)
        all_run_info = self.run_info.get()
        # generate_run_info = self.rag_env.get_generate_time()

        # print(type(all_run_info))
        # print(type(generate_run_info))
        # # exit(0)
        # all_run_info.update(generate_run_info)

        # print(all_run_info)

        # min_length = min(len(v) for v in all_run_info.values())
        # max_length = max(len(v) for v in all_run_info.values())
        # assert min_length == max_length, f"min_length {min_length} max_length {max_length}"

        results = []
        # for i in range(min_length):
        for i in range(self.count):
            data_dict = {k: v[i] for k, v in all_run_info.items()}
            results.append(data_dict)

            # data_dict = {}
            # for k,v in all_run_info.items():
            #     print(i, len(v), v)
            #     assert len(v) == self.count
            #     data_dict[k] = v[i]

        # TODO (sanzo): unified for different dataset
        from data.rgb_info import get_accuracy
        all_labels = [info['label'] for info in results]
        accuracy = get_accuracy(all_labels, info=self.__class__.__name__)

        global_info = {
            'accuracy': accuracy,
        }

        results.insert(0, global_info)

        with open(save_file, 'w') as file:
            json.dump(results, file, indent=2)

        print(f"save rag result to {save_file}")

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


class GraphRAG(RAG):

    def __init__(
        self,
        #  graph_db: NebulaDB,
        graph_db,
        graph_env: GraphLLMEnv,
        limit=30,
        depth=2,
        pruning=None,
        checkanswer=None,
    ):
        super().__init__(rag_env=graph_env, checkanswer=checkanswer)

        self.graph_env: GraphLLMEnv = graph_env
        self.db: NebulaDB = graph_db
        self.depth = depth
        self.limit = 1000000 if limit == -1 else limit
        self.pruning = pruning
        # neublagraph for get_entities, get_rel_map
        self.db.set_retriever(llm_env=graph_env.generate_llm, limit=self.limit)

    def retrieve(self, question, run_info=None):
        run_info = self.run_info if not run_info else run_info

        time_extract_entities = -time.time()
        entities = self.graph_env.get_entities(question)
        time_extract_entities += time.time()

        if len(entities) == 0:
            return []

        time_graph_query = -time.time()
        rel_map = self.db.get_rel_map(entities=entities,
                                      depth=self.depth,
                                      limit=self.limit)
        time_graph_query += time.time()

        time_clean_graph_query = -time.time()
        clean_rel_map = self.db.clean_rel_map(rel_map)
        knowledge_sequence = self.db.get_knowledge_sequence(clean_rel_map)
        time_clean_graph_query += time.time()

        if len(knowledge_sequence) == 0:
            return []

        time_graph_postprocess = -time.time()
        if self.pruning:
            nodes = self.postprocess(question, knowledge_sequence,
                                     clean_rel_map)
        else:
            nodes = self.db.build_nodes(knowledge_sequence, rel_map)
        time_graph_postprocess += time.time()

        all_retrieve_time = time_extract_entities + time_clean_graph_query + time_graph_query + time_graph_postprocess

        run_info.insert(
            graph_retrieve=all_retrieve_time,
            graph_extract_entities=time_extract_entities,
            graph_query=time_graph_query,
            graph_clean_kg_sequence=time_clean_graph_query,
            graph_postprocess=time_graph_postprocess,
        )

        return nodes

    def preprocess(self, question):
        pass

    def postprocess(self, question, knowledge_sequence, clean_rel_map):
        time_kg_pruning = -time.time()
        sorted_all_rel_scores = simple_pruning(question,
                                               knowledge_sequence,
                                               clean_rel_map,
                                               topk=self.pruning)
        time_kg_pruning += time.time()
        print_text(f'kg pruning time: {time_kg_pruning:.3f}\n', color='red')

        pruning_knowledge_sequence = [rel for rel, _ in sorted_all_rel_scores]
        pruning_knowledge_dict = {"pruning": pruning_knowledge_sequence}

        nodes = self.db.build_nodes(pruning_knowledge_sequence,
                                    pruning_knowledge_dict)
        return nodes

        triplets, _ = self.db.two_hop_parse_multi_triplets(
            pruning_knowledge_sequence)
        # print(f'len(triplets): {len(triplets)}')
        triplets = set(triplets)
        # print(f'set len(triplets): {len(triplets)}')

        triplets_txt = [f"{ent1} {rel} {ent2}" for ent1, rel, ent2 in triplets]
        all_txt = ', '.join(triplets_txt)
        print(f'all_text: \n{all_txt}')

        documents = [Document(text=all_txt)]

        parser = SentenceSplitter()
        nodes = parser.get_nodes_from_documents(documents)

        node = NodeWithScore(node=TextNode(
            text=all_txt,
            score=1.0,
            # metadata=rel_node_info,
            # excluded_embed_metadata_keys=metadata_keys,
            # excluded_llm_metadata_keys=metadata_keys,
        ))
        return [node]


class VectorRAG(RAG):

    def __init__(
        self,
        vector_db: MilvusDB,
        vector_env: VectorLLMEnv,
        checkanswer=None,
    ):
        super().__init__(rag_env=vector_env, checkanswer=checkanswer)
        self.vector_env = vector_env
        self.vector_db = vector_db

    def retrieve(self, question, run_info=None):
        run_info = self.run_info if not run_info else run_info

        time_embeding = -time.time()
        embedding = self.vector_env.get_embedding(question)
        time_embeding += time.time()

        time_query = -time.time()
        nodes = self.vector_db.retrieve_nodes(question, embedding)
        time_query += time.time()

        time_retrieve = time_embeding + time_query

        run_info.insert(vector_retrieve=time_retrieve,
                        vector_embedding=time_embeding,
                        vector_query=time_query)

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

        self.combine_mode = combine_mode

    def retrieve(self, question):
        vector_nodes = self.vector_rag.retrieve(question,
                                                run_info=self.run_info)
        graph_nodes = self.graph_rag.retrieve(question, run_info=self.run_info)

        time_combine = -time.time()
        nodes = self.knowledge_conbine(vector_nodes, graph_nodes)
        time_combine += time.time()
        self.run_info.insert(knowledge_conbine=time_combine)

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


def process(generate_llm, entity_llm, embed_model):
    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)

    vector_env = VectorLLMEnv(generate_llm=generate_llm,
                              embed_model=embed_model)

    db_name = 'rgb'

    graph_db = NebulaDB(db_name)
    vector_db = MilvusDB(db_name, bge_large.dim, store=True, retriever=True)

    vector_rag = VectorRAG(vector_db=vector_db,
                           vector_env=vector_env,
                           checkanswer=checkanswer)

    graph_rag = GraphRAG(graph_db=graph_db,
                         graph_env=graph_env,
                         limit=-1,
                         pruning=30,
                         checkanswer=checkanswer)

    hybrid_rag = HybridRAG(vector_rag=vector_rag,
                           graph_rag=graph_rag,
                           combine_mode='OR',
                           checkanswer=checkanswer)

    questions, answers = get_rgb_questions_answer()

    for id in range(0, 1):
        graph_rag.run_one(
            id,
            questions[id],
            answers[id],
            "graph_rag",
        )
        vector_rag.run_one(
            id,
            questions[id],
            answers[id],
            "vector_rag",
        )
        hybrid_rag.run_one(
            id,
            questions[id],
            answers[id],
            "hybrid_rag",
        )

    current_datetime = datetime.datetime.now()
    datetime_string = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")

    graph_rag.save_results(f'./log/graph_rag-{datetime_string}.log')
    vector_rag.save_results(f'./log/vector_rag-{datetime_string}.log')
    hybrid_rag.save_results(f'./log/hybrid_rag-{datetime_string}.log')


if __name__ == '__main__':

    llama2_7b = OllamaEnv(llm_model_name='llama2:7b', port=11434)

    llama2_13b = OllamaEnv(llm_model_name='llama2:13b', port=11434)

    bge_large = EmbeddingEnv(embed_name="BAAI/bge-large-en-v1.5",
                             embed_batch_size=20,
                             device='cuda:1')

    vll_llama2_13b = VllmEnv(llm_model_name='vllm_llama2:13b',
                             port=11434,
                             memory_utilization=0.75)

    # process(generate_llm=llama2_13b, entity_llm=llama2_7b, embed_model=bge_large)

    process(generate_llm=vll_llama2_13b,
            entity_llm=llama2_7b,
            embed_model=bge_large)
