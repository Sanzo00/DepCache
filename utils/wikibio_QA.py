from utils.llm_env import LLMEnv
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
from llama_index.core.response_synthesizers import CompactAndRefine
from utils.base import file_exist
import os
import json
from utils.pruning import simple_pruning
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Document
from rouge_score import rouge_scorer

from llama_index.core.schema import (
    # BaseNode,
    # MetadataMode,
    NodeWithScore,
    # QueryBundle,
    TextNode,
)

import time


class RAG:

    def __init__(self, questions):
        # def __init__(self, db:Union[NebulaDB,MilvusDB], questions:list[str], llm_env:LLMEnv):
        # self.db = db
        # self.questions = questions
        # self.llm_env = llm_env
        self.synthesizer = CompactAndRefine()
        self.questions = questions

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass

    def retrieve(self, question):
        pass

    def query(self, question):
        pass

    def run_one(self, id, question, answer, info):
        nodes, time_info, time_info_str = self.retrieve(question)
        # print(nodes)
        # print(len(nodes))
        # exit(0)
        time_llm = -time.time()
        response = self.synthesizer.synthesize(question, nodes).response
        time_llm += time.time()
        label = checkanswer_text(response, answer, info)
        print_text(f"{info}, quesition_{id}: {question}\n", color='green')
        print_text(f"{info}, answer_{id}: {answer}\n", color='green')
        print_text(f"{info}, label_{id}: {label}\n", color='green')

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

        return label

    def run(self, answers, select=None):
        if select:
            for i in select:
                print(f'##### question {i}')
                q = self.questions[i]
                answer = answers[i]
                nodes = self.retrieve(q)
                response = self.synthesizer.synthesize(q, nodes).response

                label = checkanswer(response, answer)
                print_text(f"quesition_{i}: {q}", color='green')
                print_text(f"answer_{i}: {answer}", color='green')
                print_text(f'label_{i}: {label}', color='green')
        else:
            for i, q in enumerate(questions):
                nodes = self.retrieve(q)
                answer = answers[i]

                response = self.synthesizer.synthesize(q, nodes).response
                label = checkanswer(response, answer)

                print_text(f"quesition_{i}: {q}", color='green')
                print_text(f"answer_{i}: {answer}", color='green')
                print_text(f'label_{i}: {label}', color='green')


class GraphRAG(RAG):

    def __init__(self,
                 graph_db: NebulaDB,
                 questions,
                 llm_env: LLMEnv,
                 limit=30,
                 depth=2,
                 pruning=None):
        super().__init__(questions)
        self.db = graph_db
        # self.questions = questions
        self.llm_env = llm_env
        self.depth = depth
        self.limit = 1000000 if limit == -1 else limit
        self.pruning = pruning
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
        entities = self.db.get_entities(question)
        time_extract_entities += time.time()
        if len(entities) == 0:
            return [], [time_extract_entities, time_extract_entities, 0, 0, 0], time_info_str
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
            return [], [time_extract_entities, time_extract_entities, time_graph_query, time_clean_graph_query, 0], time_info_str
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

    def __init__(self, vector_db: MilvusDB, questions, llm_env: LLMEnv):
        super().__init__(questions)
        self.db = vector_db
        # self.questions = questions
        self.llm_env = llm_env

    def retrieve(self, question):

        time_embeding = -time.time()
        embedding = self.llm_env.embed_model.get_text_embedding(question)
        time_embeding += time.time()

        time_query = -time.time()
        nodes = vector_db.retrieve_nodes(question, embedding)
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
            questions,
            llm_env: LLMEnv,
            combine_mode='AND'):

        super().__init__(questions)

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


# checkanswer for text generation
def checkanswer_text(prediction, ground_truth, info, verbose=False):
        # 初始化ROUGE评分器
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    output_file = f"{info}_rouge_scores.txt"
    with open(output_file, 'a', encoding='utf-8') as f:
        # 计算ROUGE分数
        scores = scorer.score(prediction, ground_truth)
            
        # 提取精确度（precision）
        rouge1_precision = scores['rouge1'].precision
        rouge2_precision = scores['rouge2'].precision
        rougeL_precision = scores['rougeL'].precision
            
        # 判断精确度是否大于0.5
        label = any([
            rouge1_precision > 0.5,
            rouge2_precision > 0.5,
            rougeL_precision > 0.5
        ])
            
        # 保存结果到文件
        f.write(f"{rouge1_precision:.4f}\t{rouge2_precision:.4f}\t{rougeL_precision:.4f}\t{label}\n")

    return label


def get_accuracy(labels):
    tt = 0
    for label in labels:
        if label == 1:
            tt += 1
    return tt / len(labels)


def get_rgb_questions_answer():
    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "./rag-cache/data/rgb/en.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"

    # read rgb data
    questions = []
    answers = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            questions.append(json.loads(line)['query'])
            answers.append(json.loads(line)['answer'])
    return questions, answers


def get_bio_questions_answer():
    home_dir = os.path.expanduser("~")
    data_dir = os.path.join(home_dir, "./rag-cache/data/wiki-bio/wikipedia-biography-dataset")

    for subset in ['train', 'valid', 'test']:
        box_file_path = os.path.join(data_dir, subset, f'{subset}.box')
        nb_file_path = os.path.join(data_dir, subset, f'{subset}.nb')
        sent_file_path  = os.path.join(data_dir, subset, f'{subset}.sent')
        
        with open(box_file_path, 'r', encoding='utf-8') as file:
            box_lines = file.readlines()
        with open(nb_file_path, 'r', encoding='utf-8') as file:
            nb_lines = file.readlines()
        nb_lines = [int(line.strip()) for line in nb_lines]
        with open(sent_file_path, 'r', encoding='utf-8') as file:
            sent_lines = file.readlines()
        sent_lines = [line.strip() for line in sent_lines]

    
        sentence_index = 0
        questions = []
        answers = []

         # 解析 box 文件中的问题
        for i, line in enumerate(box_lines):
            if 'name_' in line:
                names = []
                parts = line.split('\t')
                for part in parts:
                    if part.startswith('name_'):
                        names.append(part.split(':')[1])
                question = f"Please tell me about {' '.join(names)}"
            elif 'article_title' in line:
                titles = []
                parts = line.split('\t')
                for part in parts:
                    if part.startswith('article_title'):
                        titles.append(part.split(':')[1])
                question = f"Please tell me about {' '.join(titles)}"
            else:
                # 跳过当前 box_lines，确保 question 和 answer 一一对应
                sentence_index += nb_lines[i]
                continue
            
            # 解析 nb 和 sent 文件中的答案
            num_sentences = nb_lines[i]
            answer = ' '.join(sent_lines[sentence_index:sentence_index + num_sentences])
            sentence_index += num_sentences

            questions.append(question)
            answers.append(answer)
    
    return questions, answers


if __name__ == '__main__':

    # llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)
    # llm_env = OllamaEnv(llm_mode_name='llama3:70b', port=11434, timeout=200)
    llm_env = OllamaEnv(llm_mode_name='llama2:7b', port=11434, timeout=200)

    db_name = 'rgb'

    # questions = [
    #     "The genre of the drama 'Good Sam' is what?",
    #     "Who won the 2022 Citrus Bowl?",
    # "Tell me about Lebron James?",
    # ]

    # vector_F_kg_T = sorted([161, 68, 230, 169, 138, 201, 45, 209, 86, 57, 127, 191])
    # vector_F_kg_F_vector_kg_T = sorted([10, 204, 13, 82, 149, 247, 61])

    vector_F_kg_T = sorted([140, 161, 204, 241, 253])
    vector_F_kg_F_hybrid_T = sorted(
        [10, 24, 127, 131, 143, 149, 247, 288, 296])
    print(vector_F_kg_T)
    print(vector_F_kg_F_hybrid_T)

    # questions, answers = get_rgb_questions_answer()
    questions, answers = get_bio_questions_answer()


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
                         questions=questions,
                         llm_env=llm_env,
                         limit=-1,
                         pruning=30)

    vector_db = MilvusDB(db_name, llm_env.dim, store=True, retriever=True)
    vector_rag = VectorRAG(vector_db=vector_db,
                           questions=questions,
                           llm_env=llm_env)

    hybrid_rag = HybridRAG(vector_rag=vector_rag,
                           graph_rag=graph_rag,
                           questions=questions,
                           llm_env=llm_env,
                           combine_mode='OR')

    # graph_rag.run(answers, select=vector_F_kg_T)
    # vector_rag.run(answers, select=vector_F_kg_T)

    # for id in vector_F_kg_T[:1]:
    vector_labels, graph_labels, hybrid_labels = [], [], []
    for id in range(0, 300):
        # for id in [vector_F_kg_T[4], vector_F_kg_T[4]]:
        # for id in vector_F_kg_F_hybrid_T[:]:
        graph_labels.append(
            graph_rag.run_one(id, questions[id], answers[id], "graph_rag"))
        vector_labels.append(
            vector_rag.run_one(id, questions[id], answers[id], "vector_rag"))
        hybrid_labels.append(
            hybrid_rag.run_one(id, questions[id], answers[id], "hybrid_rag"))

    vector_acc = get_accuracy(vector_labels)
    graph_acc = get_accuracy(graph_labels)
    hybrid_acc = get_accuracy(hybrid_labels)

    print(
        f'labels: graph {len(graph_labels)}, vector {len(vector_labels)}, hybrid {len(hybrid_labels)}'
    )
    
    print(
        f'accuracy: graph {graph_acc:.3f}, vector {vector_acc:.3f}, hybrid {hybrid_acc:.3f}'
    )
