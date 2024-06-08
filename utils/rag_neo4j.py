import os
import json
# from database.nebulagraph import NebulaDB
# from database.milvus import MilvusDB
from utils.llm_env import OllamaEnv
from utils.base import file_exist
# from llama_index.core.utils import print_text
from utils.rag import VectorRAG, GraphRAG, HybridRAG
from database.neo4jdb import Neo4jGraphDB, Neo4jVectorDB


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


def get_accuracy(labels):
    tt = 0
    for label in labels:
        if 0 not in label and 1 in label:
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


if __name__ == '__main__':

    # llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)
    # llm_env = OllamaEnv(llm_mode_name='llama3:70b', port=11434, timeout=200)
    llm_env = OllamaEnv(llm_mode_name='llama2:70b', port=11435, timeout=200)

    db_name = 'rgb'

    questions, answers = get_rgb_questions_answer()

    graph_retrieve_limit = 30

    graph_db = Neo4jGraphDB()
    vector_db = Neo4jVectorDB(embed_dim=1024)

    graph_rag = GraphRAG(graph_db=graph_db,
                         llm_env=llm_env,
                         limit=-1,
                         pruning=30)

    vector_rag = VectorRAG(vector_db=vector_db, llm_env=llm_env)

    hybrid_rag = HybridRAG(vector_rag=vector_rag,
                           graph_rag=graph_rag,
                           llm_env=llm_env,
                           combine_mode='OR')

    # vector_F_kg_T = sorted([140, 161, 204, 241, 253])
    # vector_F_kg_T = sorted([140])
    # vector_F_kg_F_hybrid_T = sorted(
    #     [10, 24, 127, 131, 143, 149, 247, 288, 296])
    # print(vector_F_kg_T)
    # print(vector_F_kg_F_hybrid_T)

    # questions, answers = get_rgb_questions_answer()

    # graph_rag.run(questions,
    #               answers,
    #               select=vector_F_kg_T,
    #               checkanswer=checkanswer)
    # vector_rag.run(questions,
    #                answers,
    #                select=vector_F_kg_T,
    #                checkanswer=checkanswer)
    # hybrid_rag.run(questions,
    #                answers,
    #                select=vector_F_kg_T,
    #                checkanswer=checkanswer)

    vector_labels, graph_labels, hybrid_labels = [], [], []
    for id in range(0, 300):
        # for id in [vector_F_kg_T[4], vector_F_kg_T[4]]:
        # for id in vector_F_kg_F_hybrid_T[:]:
        graph_labels.append(
            graph_rag.run_one(id,
                              questions[id],
                              answers[id],
                              "graph_rag",
                              checkanswer=checkanswer))
        vector_labels.append(
            vector_rag.run_one(id,
                               questions[id],
                               answers[id],
                               "vector_rag",
                               checkanswer=checkanswer))
        hybrid_labels.append(
            hybrid_rag.run_one(id,
                               questions[id],
                               answers[id],
                               "hybrid_rag",
                               checkanswer=checkanswer))

    vector_acc = get_accuracy(vector_labels)
    graph_acc = get_accuracy(graph_labels)
    hybrid_acc = get_accuracy(hybrid_labels)

    print(
        f'labels: graph {len(graph_labels)}, vector {len(vector_labels)}, hybrid {len(hybrid_labels)}'
    )

    print(
        f'accuracy: graph {graph_acc:.3f}, vector {vector_acc:.3f}, hybrid {hybrid_acc:.3f}'
    )
