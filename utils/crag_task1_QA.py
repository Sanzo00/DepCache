import os
import json
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OllamaEnv
from utils.base import file_exist
# from llama_index.core.utils import print_text
from utils.rag import VectorRAG, GraphRAG, HybridRAG

from langchain.llms import Ollama
from langchain.embeddings import HuggingFaceEmbeddings

from ragas.metrics import (
    answer_relevancy,  # 答案相关性
    faithfulness,  # 忠诚度
    context_recall,  # 上下文召回
    context_precision,  # 上下文精度
    context_entity_recall,  # 上下文实体召回
    answer_similarity,  # 答案语义相似性
    answer_correctness,  # 答案正确性
    context_relevancy  # 上下文相关性
)
from ragas import evaluate
from datasets import Dataset


def get_accuracy(questions, answer, predict, ollama_llm, embeddings):
    data_samples = {
        'question': questions,
        'ground_truth': answer,
        'answer': predict,
    }
    dataset = Dataset.from_dict(data_samples)
    result = evaluate(
        dataset,
        metrics=[
            # answer_relevancy, # 答案相关性
            # faithfulness, # 忠诚度
            # context_recall, # 上下文召回
            # context_precision, # 上下文精度
            # context_entity_recall, # 上下文实体召回
            # answer_similarity, # 答案语义相似性
            answer_correctness,  # 答案正确性
            # context_relevancy # 上下文相关性
        ],
        llm=ollama_llm,
        embeddings=embeddings,
    )
    return result


def get_crag_task1_questions_answer():
    home_dir = os.path.expanduser("~")
    crag_task1_data_path = os.path.join(
        home_dir, "./rag-cache/data/crag/task1/crag_task_1_v3.jsonl")
    assert file_exist(
        crag_task1_data_path), f"{crag_task1_data_path} not exist!"

    questions = []
    answers = []
    with open(crag_task1_data_path, 'r') as file:
        for line in file:
            questions.append(json.loads(line)['query'])
            answers.append(json.loads(line)['answer'])
    return questions, answers


if __name__ == '__main__':

    # llm_env = OllamaEnv(llm_mode_name='llama3:8b', port=11435)
    # llm_env = OllamaEnv(llm_mode_name='llama3:70b', port=11434, timeout=200)
    llm_env = OllamaEnv(llm_mode_name='llama2:7b', port=11434, timeout=200)

    db_name = 'crag_task1'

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

    questions, answers = get_crag_task1_questions_answer()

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
    vector_response, graph_response, hybrid_response = [], [], []
    for id in range(0, len(questions)):
        # for id in [vector_F_kg_T[4], vector_F_kg_T[4]]:
        # for id in vector_F_kg_F_hybrid_T[:]:
        graph_response.append(
            graph_rag.run_one(id,
                              questions[id],
                              answers[id],
                              "graph_rag",
                              checkanswer=None))
        vector_response.append(
            vector_rag.run_one(id,
                               questions[id],
                               answers[id],
                               "vector_rag",
                               checkanswer=None))
        hybrid_response.append(
            hybrid_rag.run_one(id,
                               questions[id],
                               answers[id],
                               "hybrid_rag",
                               checkanswer=None))

    # 创建一个 langchain LLM 实例，连接 llama3:8b
    ollama_llm = Ollama(model="llama2:70b")
    # 创建一个 langchain Embeddings 实例，连接 BAAI/bge-small-en-v1.5
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vector_acc = get_accuracy(questions, answers, vector_response, ollama_llm,
                              embeddings)
    graph_acc = get_accuracy(questions, answers, graph_response, ollama_llm,
                             embeddings)
    hybrid_acc = get_accuracy(questions, answers, hybrid_response, ollama_llm,
                              embeddings)

    print(
        f'labels: graph {len(graph_response)}, vector {len(vector_response)}, hybrid {len(hybrid_response)}'
    )

    print(
        f'accuracy: graph {graph_acc:.3f}, vector {vector_acc:.3f}, hybrid {hybrid_acc:.3f}'
    )

    # 打印以下内容可以查看对每一条数据的正确性打分
    # df = vector_acc.to_pandas()
    # output_filepath =
    #     output_dir = os.path.dirname(output_filepath)
    #     df.to_json(output_filepath, orient='records', lines=True)
