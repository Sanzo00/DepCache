from utils.llm_env import LLMEnv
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


class RAG:

    def __init__(self, llm_env: LLMEnv, checkanswer=None):
        # self.synthesizer = CompactAndRefine()
        self.synthesizer = None

        self.is_save_results = False
        self.llm_env = llm_env

        self.checkanswer = checkanswer
        self.all_run_info = {}

    def update_run_info(self, **kv_args):
        for k, v in kv_args.items():
            if k not in self.all_run_info:
                self.all_run_info[k] = []
            self.all_run_info[k].append(v)

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass

    def retrieve(self, question):
        pass

    def query(self, question):
        pass

    def run_one(self, id, question, answer, info):
        self.update_run_info(id=id, question=question, answer=answer)

        time_retrieve = -time.time()
        nodes = self.retrieve(question)
        time_retrieve += time.time()

        nodes_text = [node.get_text() for node in nodes]
        self.update_run_info(nodes_text=nodes_text)

        time_llm = -time.time()
        response = self.llm_env.synthesize_generate(
            query=question, nodes=nodes, mode=self.__class__.__name__)
        # response = self.synthesizer.synthesize(question, nodes).response
        time_llm += time.time()
        self.update_run_info(response=response)

        run_time = time_retrieve + time_llm
        self.update_run_info(run_time=run_time)

        print_text(f"{info}, quesition_{id}: {question}\n", color='blue')
        print_text(f"{info}, answer_{id}: {answer}\n", color='blue')

        if self.checkanswer:
            label = self.checkanswer(response, answer)
            print_text(f"{info}, label_{id}: {label}\n", color='blue')
            self.update_run_info(label=label)

        return response

    def save_results(self, save_file):
        if self.is_save_results:
            return None
        self.is_save_results = True
        self.all_run_info.update(self.llm_env.all_run_info)

        min_length = min(len(v) for v in self.all_run_info.values())
        max_length = max(len(v) for v in self.all_run_info.values())
        assert min_length == max_length

        results = []
        for i in range(min_length):
            data_dict = {k: v[i] for k, v in self.all_run_info.items()}
            results.append(data_dict)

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

    def run(self, questions, answers, select=None, checkanswer=None):
        if select:
            for i in select:
                print(f'##### question {i}')
                q = questions[i]
                answer = answers[i]
                # nodes, time_info, time_info_str = self.retrieve(q)
                nodes = self.retrieve(q)
                # nodes = self.retrieve(q)
                response = self.synthesizer.synthesize(q, nodes).response

                print_text(f"quesition_{i}: {q}\n", color='green')
                print_text(f"answer_{i}: {answer}\n", color='green')
                if checkanswer:
                    label = checkanswer(response, answer)
                    print_text(f'label_{i}: {label}\n', color='green')
        else:
            for i, q in enumerate(questions):
                # nodes, time_info, time_info_str = self.retrieve(q)
                nodes = self.retrieve(q)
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
        pruning=None,
        checkanswer=None,
    ):
        super().__init__(llm_env, checkanswer)
        self.db: NebulaDB = graph_db
        # self.llm_env = llm_env
        self.depth = depth
        self.limit = 1000000 if limit == -1 else limit
        self.pruning = pruning
        # neublagraph for get_entities, get_rel_map
        self.db.set_retriever(llm_env=llm_env, limit=self.limit)

    def retrieve(self, question):
        time_extract_entities = -time.time()
        entities = self.llm_env.get_entities(question)
        time_extract_entities += time.time()
        self.update_run_info(extract_entities=time_extract_entities)

        if len(entities) == 0:
            return []

        time_graph_query = -time.time()
        rel_map = self.db.get_rel_map(entities=entities,
                                      depth=self.depth,
                                      limit=self.limit)
        time_graph_query += time.time()
        self.update_run_info(graph_query=time_graph_query)

        time_clean_graph_query = -time.time()
        clean_rel_map = self.db.clean_rel_map(rel_map)
        knowledge_sequence = self.db.get_knowledge_sequence(clean_rel_map)
        time_clean_graph_query += time.time()
        self.update_run_info(clean_kg_sequence=time_clean_graph_query)

        if len(knowledge_sequence) == 0:
            return []

        time_graph_postprocess = -time.time()
        if self.pruning:
            nodes = self.postprocess(question, knowledge_sequence,
                                     clean_rel_map)
        else:
            nodes = self.db.build_nodes(knowledge_sequence, rel_map)
        time_graph_postprocess += time.time()

        self.update_run_info(graph_postprocess=time_graph_postprocess)

        all_retrieve_time = time_extract_entities + time_clean_graph_query + time_graph_query + time_graph_postprocess
        self.update_run_info(graph_retrieve=all_retrieve_time)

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
        vector_db,
        llm_env: LLMEnv,
        checkanswer=None,
    ):
        super().__init__(llm_env, checkanswer)
        self.vector_db = vector_db
        # self.llm_env = llm_env

    def retrieve(self, question):

        time_embeding = -time.time()
        embedding = self.llm_env.embed_model.get_embedding(question)
        time_embeding += time.time()
        self.update_run_info(embedding=time_embeding)

        time_query = -time.time()
        nodes = self.vector_db.retrieve_nodes(question, embedding)
        time_query += time.time()
        self.update_run_info(vector_query=time_query)

        time_retrieve = time_embeding + time_query
        self.update_run_info(vector_retrieve=time_retrieve)

        return nodes

    def preprocess(self, question):
        pass

    def postprocess(self, question):
        pass


class HybridRAG(RAG):

    def __init__(
        self,
        vector_rag: VectorRAG,
        graph_rag: GraphRAG,
        llm_env: LLMEnv,
        combine_mode='AND',
        checkanswer=None,
    ):
        super().__init__(llm_env, checkanswer)

        self.graph_rag = graph_rag
        self.vector_rag = vector_rag

        # self.llm_env = llm_env

        self.combine_mode = combine_mode

    def retrieve(self, question):
        vector_nodes = self.vector_rag.retrieve(question)
        graph_nodes = self.graph_rag.retrieve(question)

        time_combine = -time.time()
        nodes = self.knowledge_conbine(vector_nodes, graph_nodes)
        time_combine += time.time()
        self.update_run_info(knowledge_conbine=time_combine)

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


if __name__ == '__main__':
    llm_env = OllamaEnv(llm_mode_name='llama2:7b', port=11434)

    db_name = 'rgb'

    graph_db = NebulaDB(db_name)
    vector_db = MilvusDB(db_name, llm_env.dim, store=True, retriever=True)

    vector_rag = VectorRAG(vector_db=vector_db,
                           llm_env=llm_env,
                           checkanswer=checkanswer)
    graph_rag = GraphRAG(graph_db=graph_db,
                         llm_env=llm_env,
                         limit=-1,
                         pruning=30,
                         checkanswer=checkanswer)

    hybrid_rag = HybridRAG(vector_rag=vector_rag,
                           graph_rag=graph_rag,
                           llm_env=llm_env,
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
