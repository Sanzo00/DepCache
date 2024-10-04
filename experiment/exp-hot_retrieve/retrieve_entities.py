# import datetime
# from utils.rag import RAG, GraphRAG, VectorRAG, HybridRAG
import json
import matplotlib.pyplot as plt
import numpy as np
from utils.base import get_date_now
from collections import Counter
from data.rgb_info import (
    get_rgb_questions_answer,
    # checkanswer
)
# from data.multihop_info import (get_multihop_questions_answer,
# multihop_checkanswer)
from utils.llm_env import (
    OllamaEnv,
    # EmbeddingEnv,
    # VllmEnv
)
from utils.rag_env import (
    GraphLLMEnv,
    # VectorLLMEnv
)
# from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB

import argparse

from llama_index.core.prompts.base import PromptTemplate
from llama_index.core.prompts.prompt_type import PromptType

QA_graph_prompt = (
    "You are an expert Q&A system that is trusted around the world. "
    "Always answer the query using the provided context information, and not prior knowledge. "
    "Some rules to follow:\n"
    "1. Never directly reference the given context in your answer.\n"
    "2. Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.\n"
    "Context information is below.\n"
    "---------------------\n"
    "{context}\n"
    "---------------------\n"
    # "Given the context information and not prior knowledge, answer the query. Note that only answer questions and explain what context information you used to answer, without any other explanation.\n"
    # "Given the context information and not prior knowledge, answer the query. Additionally, indicate how many pieces of contextual information were used in the answer and provide the specific content of that context in list form.\n"
    "Given the context information and not prior knowledge, answer the query. Also, list the contextual information you used in your answer.\n"
    "Query: {query}\n"
    # "Given the context information answer the query.\n"
    "Answer:")

QA_graph_prompt_template = PromptTemplate(
    QA_graph_prompt,
    prompt_type=PromptType.SUMMARY,
)


def plot_cdf(access_counts, output_file_name='cdf_access_counts.png'):
    # Sort access counts in descending order
    access_counts = np.array(sorted(access_counts, reverse=True))

    # Calculate CDF
    cdf = np.cumsum(access_counts) / np.sum(access_counts) * 100

    # Generate x-axis ratio (0 to 100)
    n = len(cdf)
    x = np.arange(0, n) * 100 / n

    target = 20
    index = np.abs(x - target).argmin()

    # Plot CDF curve
    plt.figure(figsize=(4, 3))
    plt.step(x, cdf, where='post', label='CDF', color='blue')
    plt.xlabel('Ratio of entities (%)', fontsize=15)
    plt.ylabel('CDF', fontsize=15)
    plt.grid(True)
    plt.title('rgb dataset', fontsize=15)

    # Add red point at (20%, 80%) with label
    plt.plot(x[index], cdf[index], 'ro')
    plt.text(x[index],
             cdf[index] + 0.02,
             f'({x[index]:.0f}%,{cdf[index]:.0f}%)',
             fontsize=12,
             color='red',
             ha='right')

    # Plot orange line for uniform distribution
    x_uniform = np.linspace(0, 100, 10)
    y_uniform = np.linspace(0, 100, 10)
    plt.plot(x_uniform,
             y_uniform,
             label='Uniform Distribution',
             color='orange')

    # Save the plot
    plt.savefig(output_file_name, dpi=300, bbox_inches='tight')
    print(f"Saved to {output_file_name}")


def get_entity_frequency(dataset):
    question = None
    db_entities = None
    if dataset == 'rgb':
        questions, _ = get_rgb_questions_answer()
        db_entities = graph_db.entities

    counter = Counter()
    results = []
    for question in questions:
        entities = graph_env.get_entities_without_synonmy(question)

        print(f"question: {question}")
        print(f"entities: {entities}")

        if db_entities:
            entities = set(entities) & db_entities
            print(f'filter entities: {entities}')

        counter.update(entities)

        results.append({
            'question': question,
            'entities': list(entities),
        })

    save_json = f'{dataset}_entities_{get_date_now()}.json'
    with open(save_json, 'w', encoding='utf-8') as output_file:
        json.dump(results, output_file, ensure_ascii=False, indent=2)

    entity_frequency = [count for _, count in counter.items()]
    sorted_entity_frequency = sorted(entity_frequency, reverse=True)
    print(sorted_entity_frequency)
    return sorted_entity_frequency


def get_entity_frequecy_from_json(json_file):
    with open(json_file, 'r', encoding='utf-8') as file:
        data = json.load(file)

    counter = Counter()

    for item in data:
        counter.update(item['entities'])

    entity_frequency = [count for _, count in counter.items()]
    sorted_entity_frequency = sorted(entity_frequency, reverse=True)
    print(sorted_entity_frequency)
    return sorted_entity_frequency


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="")

    parser.add_argument("--generate",
                        type=str,
                        help="generate model",
                        default='llama2:13b')
    parser.add_argument("--entity",
                        type=str,
                        help="extract entity model (for GraphRAG)",
                        default='gemma:2b-instruct')

    parser.add_argument("--embed",
                        type=str,
                        help="embedding model",
                        default='BAAI/bge-large-en-v1.5')
    parser.add_argument("--dataset", type=str, help="dataset", default='rgb')
    parser.add_argument("--num", type=int, help="number question", default=20)

    parser.add_argument("--pruning", type=int, help="", default=30)
    parser.add_argument("--vllm_memory",
                        type=float,
                        help="memory utilization of vllm",
                        default=0.80)
    parser.add_argument("--vector_topk",
                        type=int,
                        help="chunks number of vector retrieve",
                        default=3)

    args = parser.parse_args()
    print(args)

    entity_llm = OllamaEnv(llm_model_name='gemma:2b-instruct')
    generate_llm = OllamaEnv(llm_model_name='llama2:7b')

    print("generate_llm", generate_llm)
    print("entity_llm", entity_llm)

    graph_db = NebulaDB(args.dataset)
    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)

    # entity_frequency = get_entity_frequency(dataset=args.dataset)
    entity_frequency = get_entity_frequecy_from_json(
        json_file='rgb_entities_2024-09-20_19-57-06.json')

    plot_cdf(entity_frequency, output_file_name='cdf_access_counts.png')
