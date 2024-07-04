import json
import os
from utils.llm_env import LLMEnv
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
from llama_index.core.response_synthesizers import CompactAndRefine
from utils.pruning import simple_pruning
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Document
from data.rgb_info import get_rgb_questions_answer

from llama_index.core.schema import (
    # BaseNode,
    # MetadataMode,
    NodeWithScore,
    # QueryBundle,
    TextNode,
)

import time


class RAG:

    def __init__(self):
        # def __init__(self, db:Union[NebulaDB,MilvusDB], questions:list[str], llm_env:LLMEnv):
        # self.db = db
        # questions = questions
        # self.llm_env = llm_env
        self.synthesizer = CompactAndRefine()

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass

    def retrieve(self, question):
        pass

    def query(self, question):
        pass

    def run_one(self, id, question, answer, info, checkanswer=None):
        nodes, time_info, time_info_str = self.retrieve(question)
        # print(f"nodes:{nodes}")
        # print(len(nodes))
        # exit(0)
        class_name = self.__class__.__name__
        print(f"class_name:{class_name}")
        nodes_text = [node.get_text() for node in nodes]
        time_llm = -time.time()
        response = self.llm_env.synthesize_generate(query = question,nodes = nodes,mode = class_name)
        print(f"response:{response}")

        print_text(f"{info}, quesition_{id}: {question}\n", color='green')
        print_text(f"{info}, answer_{id}: {answer}\n", color='green')
        if checkanswer:
            label = checkanswer(response, answer)
            print_text(f"{info}, label_{id}: {label}\n", color='green')
            response = label

        time_retrieve = time_info[0]
        run_time = time_retrieve + time_llm

        time_log = ', '.join([
            f'{name} {time_cost:.3f}'
            for time_cost, name in zip(time_info, time_info_str)
        ])

        print_text(f'{info}_retrieve {time_log}\n', color='red')
        print_text(
            f'{info}: run_time {run_time:.3f}, retrieve {time_retrieve:.3f}, generate {time_llm:.3f}\n',
            color='red')

        print()

        return response
    # def run_one(self, id, question, answer, info, checkanswer=None):
    #     nodes, time_info, time_info_str = self.retrieve(question)
    #     # print(nodes)
    #     # print(len(nodes))
    #     # exit(0)
    #     nodes_text = [node.get_text() for node in nodes]
    #     time_llm = -time.time()
    #     response = self.llm_env.synthesize_generate(query = question,nodes = nodes)
    #     print(f"response:{response}")
    #     exit(0)
    #     # response = self.synthesizer.synthesize(question, nodes).response
    #     time_llm += time.time()

    #     generate = response

    #     print_text(f"{info}, quesition_{id}: {question}\n", color='green')
    #     print_text(f"{info}, answer_{id}: {answer}\n", color='green')
    #     print_text(f"{info}, response_{id}: {response}\n", color='green')
    #     if checkanswer:
    #         label = checkanswer(response, answer)
    #         print_text(f"{info}, label_{id}: {label}\n", color='green')
    #         response = label

    #     # Prepare data to write to JSON file
    #     data_to_write = {
    #         'id': id,
    #         'question': question,
    #         'answer': answer,
    #         'response': generate,
    #         'nodes_text': nodes_text,
    #         'label':response
    #     }

    #     # Get class name and create JSON file name
    #     class_name = self.__class__.__name__
    #     json_file_name = f"{class_name}7b.json"

    #     # Check if file exists and read existing data
    #     if os.path.exists(json_file_name):
    #         with open(json_file_name, 'r') as file:
    #             existing_data = json.load(file)
    #     else:
    #         existing_data = []

    #     # Append new data
    #     existing_data.append(data_to_write)

    #     # Write updated data back to JSON file
    #     with open(json_file_name, 'w') as file:
    #         json.dump(existing_data, file, indent=4)

    #     time_retrieve = time_info[0]
    #     run_time = time_retrieve + time_llm

    #     time_log = ', '.join([
    #         f'{name} {time_cost:.3f}'
    #         for time_cost, name in zip(time_info, time_info_str)
    #     ])

    #     print_text(f'{info}_retrieve {time_log}\n', color='red')
    #     print_text(
    #         f'{info}: run_time {run_time:.3f}, retrieve {time_retrieve:.3f}, generate {time_llm:.3f}\n',
    #         color='red')

    #     print()
        
        


    #     return response

    def run(self, questions, answers, select=None, checkanswer=None):
        if select:
            for i in select:
                print(f'##### question {i}')
                q = questions[i]
                answer = answers[i]
                nodes, time_info, time_info_str = self.retrieve(q)
                # nodes = self.retrieve(q)
                response = self.synthesizer.synthesize(q, nodes).response

                print_text(f"quesition_{i}: {q}\n", color='green')
                print_text(f"answer_{i}: {answer}\n", color='green')
                if checkanswer:
                    label = checkanswer(response, answer)
                    print_text(f'label_{i}: {label}\n', color='green')
        else:
            for i, q in enumerate(questions):
                nodes, time_info, time_info_str = self.retrieve(q)
                answer = answers[i]

                response = self.synthesizer.synthesize(q, nodes).response

                print_text(f"quesition_{i}: {q}", color='green')
                print_text(f"answer_{i}: {answer}", color='green')
                if checkanswer:
                    label = checkanswer(response, answer)
                    print_text(f'label_{i}: {label}', color='green')


class GraphRAG(RAG):

    def __init__(
            self,
            #  graph_db: NebulaDB,
            graph_db,
            llm_env: LLMEnv,
            limit=30,
            depth=2,
            pruning=None):
        super().__init__()
        self.db = graph_db
        self.llm_env = llm_env
        self.depth = depth
        self.limit = 1000000 if limit == -1 else limit
        self.pruning = pruning
        # neublagraph for get_entities, get_rel_map
        self.db.set_retriever(llm_env=llm_env, limit=self.limit)

    def retrieve(self, question):
        # entities = self.db.get_entities(question)
        # rel_map = self.db.get_rel_map(entities=entities, depth=2, limit=30)
        # clean_rel_map = self.db.clean_rel_map(rel_map)

        # knowledge_sequence = self.db.get_knowledge_sequence(rel_map)
        # clean_knowledge_sequence = self.db.clean_kg_sequences(knowledge_sequence)
        # print_text(f"\nclean_knowledge_sequence: {clean_knowledge_sequence}\n", color='yellow')

        # clean_rel_map = self.db.clean_rel_map(rel_map)
        # print_text(f"\nclean_rel_map: {clean_rel_map}\n", color='yellow')
        # # return clean_rel_map

        time_info_str = [
            'retrieve', 'entities', 'query', 'clean_query', 'postprocess'
        ]

        # return clean_knowledge_sequence
        time_extract_entities = -time.time()
        # entities = self.db.get_entities(question)
        entities = self.llm_env.get_entities(question)
        time_extract_entities += time.time()
        if len(entities) == 0:
            return [], [time_extract_entities, time_extract_entities, 0, 0,
                        0], time_info_str
        # print_text(f'entities: {entities}\n', color='red')
        # print(f'type entities: {type(entities)}')

        # Get SubGraph from Graph Store as Knowledge Sequence
        # knowledge_sequence, rel_map = self.db._get_knowledge_sequence(entities)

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
            return [], [
                time_extract_entities, time_extract_entities, time_graph_query,
                time_clean_graph_query, 0
            ], time_info_str

        # self.clean_kg_sequences

        # print(type(knowledge_sequence), type(rel_map))

        # for seq in knowledge_sequence[:10]:
        #     print(seq)

        # print(rel_map.keys())
        # for k,v in rel_map.items():
        #     for seq in v[:10]:
        #         print(seq)

        # print(clean_rel_map.keys())
        # for k,v in clean_rel_map.items():
        #     for seq in v[:10]:
        #         print(seq)
        #     exit(0)

        time_graph_postprocess = -time.time()
        if self.pruning:
            nodes = self.postprocess(question, knowledge_sequence,
                                     clean_rel_map)
        else:
            nodes = self.db._build_nodes(knowledge_sequence, rel_map)

        time_graph_postprocess += time.time()

        all_retrieve_time = time_extract_entities + time_clean_graph_query + time_graph_query + time_graph_postprocess

        # print_text(f'graph_rag: all_time {all_retrieve_time:.3f}s, entities {time_extract_entities:.3f}s, query {time_graph_query:.3F}s, clean_query {time_clean_graph_query:.3f}s, postprocess {time_graph_postprocess:.3f}s\n', color='red')

        time_info = [
            all_retrieve_time, time_extract_entities, time_clean_graph_query,
            time_graph_query, time_graph_postprocess
        ]

        # time_info_str = f'graph_rag_retrieve: all_time {all_retrieve_time:.3f}s, entities {time_extract_entities:.3f}s, query {time_graph_query:.3F}s, clean_query {time_clean_graph_query:.3f}s, postprocess {time_graph_postprocess:.3f}s\n'

        return nodes, time_info, time_info_str

    # def run(self, select=None):
    #     for q in questions:
    #         nodes = self.retrieve(q)
    #         response = self.synthesizer.synthesize(q, nodes)

    def preprocess(self, question):
        pass

    def postprocess(self, question, knowledge_sequence, clean_rel_map):
        # sorted_all_rel_scores = simple_pruning(question, clean_rel_map, topk=self.pruning)
        time_kg_pruning = -time.time()
        sorted_all_rel_scores = simple_pruning(question,
                                               knowledge_sequence,
                                               clean_rel_map,
                                               topk=self.pruning)
        time_kg_pruning += time.time()
        print(f'kg pruning time: {time_kg_pruning:.3f}')

        pruning_knowledge_sequence = [rel for rel, _ in sorted_all_rel_scores]
        pruning_knowledge_dict = {"pruning": pruning_knowledge_sequence}

        nodes = self.db._build_nodes(pruning_knowledge_sequence,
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

        # for node in nodes:
        #     print(node.text)
        # exit(0)

        # return nodes


class VectorRAG(RAG):

    def __init__(self, vector_db, llm_env: LLMEnv):
        super().__init__()
        self.vector_db = vector_db
        self.llm_env = llm_env

    def retrieve(self, question):

        time_embeding = -time.time()
        embedding = self.llm_env.embed_model.get_text_embedding(question)
        time_embeding += time.time()

        time_query = -time.time()
        nodes = self.vector_db.retrieve_nodes(question, embedding)
        time_query += time.time()
        # print(f'nodes:\n{nodes}')
        # for node in nodes:
        #     print_text(f'{node.text}\n', color='yellow')
        time_retrieve = time_embeding + time_query
        time_info = [time_retrieve, time_embeding, time_query]

        # time_info_str = f'vector_rag_retrieve: all_time {time_retrieve:.3f}s, embedding {time_embeding:.3f}s, query {time_query:.3F}s\n'

        # time_info_str = f'graph_rag_retrieve: all_time {all_retrieve_time:.3f}s, entities {time_extract_entities:.3f}s, query {time_graph_query:.3F}s, clean_query {time_clean_graph_query:.3f}s, postprocess {time_graph_postprocess:.3f}s\n'

        time_info_str = ['retrieve', 'embedding', 'query']

        return nodes, time_info, time_info_str

    # def run(self):
    #     for q in questions:
    #         nodes = self.retrieve(q)
    #         response = self.synthesizer.synthesize(q, nodes)

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass


class HybridRAG(RAG):

    def __init__(
            self,
            #  vector_db: MilvusDB,
            #  graph_db: NebulaDB,
            vector_rag: VectorRAG,
            graph_rag: GraphRAG,
            llm_env: LLMEnv,
            combine_mode='AND'):
        super().__init__()
        # self.vector_db = vector_db
        # self.graph_db = graph_db
        # self.graph_db.set_retriever(llm_env=llm_env, limit=limit)

        self.graph_rag = graph_rag
        self.vector_rag = vector_rag

        self.llm_env = llm_env

        self.combine_mode = combine_mode

    def retrieve(self, question):
        vector_nodes, vector_time_info, vector_time_info_str = self.vector_rag.retrieve(
            question)
        graph_nodes, graph_time_info, graph_time_info_str = self.graph_rag.retrieve(
            question)

        time_combine = -time.time()
        nodes = self.knowledge_conbine(vector_nodes, graph_nodes)
        time_combine += time.time()

        v_retrieve, v_embed, v_query = vector_time_info
        g_retrieve, g_entities, g_clean_query, g_query, g_post = graph_time_info

        retrieve = v_retrieve + g_retrieve + time_combine
        time_info = [
            retrieve, v_embed, g_entities, v_query, g_query, g_clean_query,
            g_post, time_combine
        ]

        time_info_str = [
            'retrieve', 'v_embed', 'g_entities', 'v_query', 'g_query',
            'g_clean_query', 'g_post', 'combine'
        ]

        return nodes, time_info, time_info_str

    # def retrieve(self, question):

    #     embedding = self.llm_env.embed_model.get_text_embedding(question)

    #     vector_nodes = vector_db.retrieve_nodes(question, embedding)
    #     # print(f'nodes:\n{nodes}')
    #     # for node in nodes:
    #     #     print_text(f'{node.text}\n', color='yellow')

    #     entities = self.graph_db.get_entities(question)
    #     knowledge_sequence, rel_map = self.graph_db._get_knowledge_sequence(
    #         entities)
    #     graph_nodes = self.graph_db._build_nodes(knowledge_sequence, rel_map)

    #     nodes = self.knowledge_conbine(vector_nodes, graph_nodes)
    #     return nodes

    def knowledge_conbine(self, vector_nodes, kg_nodes):

        vector_ids = {n.node.node_id for n in vector_nodes}
        kg_ids = {n.node.node_id for n in kg_nodes}

        all_ids = {n.node.node_id: n for n in vector_nodes}
        all_ids.update({n.node.node_id: n for n in kg_nodes})

        if self.combine_mode == "AND":
            combine_ids = vector_ids.intersection(kg_ids)
        else:
            combine_ids = vector_ids.union(kg_ids)
        combine_nodes = [all_ids[rid] for rid in combine_ids]

        print(
            f'vector_nodes: {len(vector_ids)}, kg_nodes: {len(kg_ids)}, all_nodes: {len(all_ids)}, combine_nodes: {len(combine_ids)}'
        )

        return combine_nodes


def checkanswer(prediction, ground_truth, verbose=False):

    prediction = prediction.lower()
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        flag = True
        if isinstance(instance, list):
            flag = False
            instance = [i.lower() for i in instance]
            for i in instance:
                if i in prediction:
                    flag = True
                    break
        else:
            instance = instance.lower()
            if instance not in prediction:
                flag = False
        labels.append(int(flag))

    return labels


if __name__ == '__main__':

    # llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)
    # llm_env = OllamaEnv(llm_mode_name='llama3:70b', port=11434, timeout=200)
    llm_env = OllamaEnv(llm_mode_name='llama2:7b', port=11435, timeout=200)

    db_name = 'rgb'

    # print(questions)
    # print(answers)
    # print(len(questions), len(answers))

    graph_retrieve_limit = 30

    graph_db = NebulaDB(db_name)
    # graph_rag = GraphRAG(graph_db=graph_db,
    #                      questions=questions,
    #                      llm_env=llm_env,
    #                      limit=graph_retrieve_limit)

    graph_rag = GraphRAG(graph_db=graph_db,
                         llm_env=llm_env,
                         limit=-1,
                         pruning=30)

    vector_db = MilvusDB(db_name, llm_env.dim, store=True, retriever=True)
    vector_rag = VectorRAG(vector_db=vector_db, llm_env=llm_env)

    hybrid_rag = HybridRAG(vector_rag=vector_rag,
                           graph_rag=graph_rag,
                           llm_env=llm_env,
                           combine_mode='OR')

    # questions = [
    #     "The genre of the drama 'Good Sam' is what?",
    #     "Who won the 2022 Citrus Bowl?",
    # "Tell me about Lebron James?",
    # ]

    # vector_F_kg_T = sorted([161, 68, 230, 169, 138, 201, 45, 209, 86, 57, 127, 191])
    # vector_F_kg_F_vector_kg_T = sorted([10, 204, 13, 82, 149, 247, 61])

    vector_F_kg_T = sorted([140, 161, 204, 241, 253])
    vector_F_kg_T = sorted([140])
    vector_F_kg_F_hybrid_T = sorted(
        [10, 24, 127, 131, 143, 149, 247, 288, 296])
    print(vector_F_kg_T)
    print(vector_F_kg_F_hybrid_T)

    questions, answers = get_rgb_questions_answer()

    graph_rag.run(questions,
                  answers,
                  select=vector_F_kg_T,
                  checkanswer=checkanswer)
    vector_rag.run(questions,
                   answers,
                   select=vector_F_kg_T,
                   checkanswer=checkanswer)
    hybrid_rag.run(questions,
                   answers,
                   select=vector_F_kg_T,
                   checkanswer=checkanswer)
