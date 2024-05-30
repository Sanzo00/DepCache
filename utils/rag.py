from utils.llm_env import LLMEnv
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
from llama_index.core.response_synthesizers import CompactAndRefine
from utils.base import file_exist
import os
import json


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
        nodes = self.retrieve(question)
        # print(nodes)
        # print(len(nodes))
        # exit(0)
        response = self.synthesizer.synthesize(question, nodes).response
        label = checkanswer(response, answer)
        print_text(f"{info}, quesition_{id}: {question}\n", color='green')
        print_text(f"{info}, answer_{id}: {answer}\n", color='green')
        print_text(f"{info}, label_{id}: {label}\n", color='green')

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
                 limits=30):
        super().__init__(questions)
        self.db = graph_db
        # self.questions = questions
        self.llm_env = llm_env

        self.db.set_retriever(llm_env=llm_env, limits=limits)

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

        # return clean_knowledge_sequence
        entities = self.db.get_entities(question)
        # print_text(f'entities: {entities}\n', color='red')
        # print(f'type entities: {type(entities)}')

        # Get SubGraph from Graph Store as Knowledge Sequence
        knowledge_sequence, rel_map = self.db._get_knowledge_sequence(entities)
        nodes = self.db._build_nodes(knowledge_sequence, rel_map)
        return nodes

    # def run(self, select=None):
    #     for q in questions:
    #         nodes = self.retrieve(q)
    #         response = self.synthesizer.synthesize(q, nodes)

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass


class VectorRAG(RAG):

    def __init__(self, vector_db: MilvusDB, questions, llm_env: LLMEnv):
        super().__init__(questions)
        self.db = vector_db
        # self.questions = questions
        self.llm_env = llm_env

    def retrieve(self, question):

        embedding = self.llm_env.embed_model.get_text_embedding(question)
        nodes = vector_db.retrieve_nodes(question, embedding)
        # print(f'nodes:\n{nodes}')
        # for node in nodes:
        #     print_text(f'{node.text}\n', color='yellow')
        return nodes

    # def run(self):
    #     for q in questions:
    #         nodes = self.retrieve(q)
    #         response = self.synthesizer.synthesize(q, nodes)

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass


class HybridRAG(RAG):

    def __init__(self,
                 vector_db: MilvusDB,
                 graph_db: NebulaDB,
                 questions,
                 llm_env: LLMEnv,
                 limits=30,
                 combine_mode='AND'):
        super().__init__(questions)
        self.vector_db = vector_db

        self.graph_db = graph_db
        self.graph_db.set_retriever(llm_env=llm_env, limits=limits)

        self.llm_env = llm_env

        self.combine_mode = combine_mode

    def retrieve(self, question):

        embedding = self.llm_env.embed_model.get_text_embedding(question)
        vector_nodes = vector_db.retrieve_nodes(question, embedding)
        # print(f'nodes:\n{nodes}')
        # for node in nodes:
        #     print_text(f'{node.text}\n', color='yellow')

        entities = self.graph_db.get_entities(question)
        knowledge_sequence, rel_map = self.graph_db._get_knowledge_sequence(
            entities)
        graph_nodes = self.graph_db._build_nodes(knowledge_sequence, rel_map)

        nodes = self.knowledge_conbine(vector_nodes, graph_nodes)
        return nodes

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


if __name__ == '__main__':

    # llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)
    # llm_env = OllamaEnv(llm_mode_name='llama3:70b', port=11434, timeout=200)
    llm_env = OllamaEnv(llm_mode_name='llama2:70b', port=11434, timeout=200)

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

    questions, answers = get_rgb_questions_answer()

    # print(questions)
    # print(answers)
    # print(len(questions), len(answers))

    graph_retrieve_limits = 30

    graph_db = NebulaDB(db_name)
    graph_rag = GraphRAG(graph_db=graph_db,
                         questions=questions,
                         llm_env=llm_env,
                         limits=graph_retrieve_limits)

    vector_db = MilvusDB(db_name, llm_env.dim, store=True, retriever=True)
    vector_rag = VectorRAG(vector_db=vector_db,
                           questions=questions,
                           llm_env=llm_env)

    hybrid_rag = HybridRAG(vector_db=vector_db,
                           graph_db=graph_db,
                           questions=questions,
                           llm_env=llm_env,
                           limits=graph_retrieve_limits,
                           combine_mode='OR')

    # graph_rag.run(answers, select=vector_F_kg_T)
    # vector_rag.run(answers, select=vector_F_kg_T)

    # for id in vector_F_kg_T[:1]:
    for id in vector_F_kg_F_hybrid_T[:]:
        graph_rag.run_one(id, questions[id], answers[id], "graph_rag")
        vector_rag.run_one(id, questions[id], answers[id], "vector_rag")
        hybrid_rag.run_one(id, questions[id], answers[id], "hybrid_rag")
