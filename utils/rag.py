from utils.llm_env import LLMEnv
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from llama_index.core.utils import print_text
from utils.llm_env import OllamaEnv
from llama_index.core.response_synthesizers import CompactAndRefine


class RAG:

    def __init__(self):
        # def __init__(self, db:Union[NebulaDB,MilvusDB], questions:list[str], llm_env:LLMEnv):
        # self.db = db
        # self.questions = questions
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

    def run(self):
        pass


class GraphRAG(RAG):

    def __init__(self, graph_db: NebulaDB, questions, llm_env: LLMEnv):
        super().__init__()
        self.db = graph_db
        self.questions = questions
        self.llm_env = llm_env

        self.db.set_retriever(llm_env=llm_env)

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

    def run(self):
        for q in questions:
            nodes = self.retrieve(q)
            response = self.synthesizer.synthesize(q, nodes)

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass


class VectorRAG(RAG):

    def __init__(self, vector_db: NebulaDB, questions, llm_env: LLMEnv):
        super().__init__()
        self.db = vector_db
        self.questions = questions
        self.llm_env = llm_env

    def retrieve(self, question):

        embedding = self.llm_env.embed_model.get_text_embedding(question)
        nodes = vector_db.retrieve_nodes(question, embedding)
        # print(f'nodes:\n{nodes}')
        # for node in nodes:
        #     print_text(f'{node.text}\n', color='yellow')
        return nodes

    def run(self):
        for q in questions:
            nodes = self.retrieve(q)
            response = self.synthesizer.synthesize(q, nodes)

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass


if __name__ == '__main__':

    llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)

    db_name = 'kelm_100k'

    # question = "Tell me about Lebron James?"

    questions = [
        "The genre of the drama 'Good Sam' is what?",
        "Who won the 2022 Citrus Bowl?",
        # "What position did Jason Semore hold at Valdosta State before returning to Georgia Tech?",
        # "How many vehicles did Tesla deliver in 2021?",
        # "Which company acquired ShowBiz Cinemas?",
    ]

    graph_db = NebulaDB(db_name)
    graph_rag = GraphRAG(graph_db=graph_db,
                         questions=questions,
                         llm_env=llm_env)
    graph_rag.run()

    db_name = 'rgb_bge'
    vector_db = MilvusDB(db_name, llm_env.dim, store=True, retriever=True)
    vector_rag = VectorRAG(vector_db=vector_db,
                           questions=questions,
                           llm_env=llm_env)
    vector_rag.run()
