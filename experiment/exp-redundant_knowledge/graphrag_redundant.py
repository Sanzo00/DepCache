import datetime
from utils.rag import (
    RAG,
    GraphRAG,
    # VectorRAG, HybridRAG
)
from data.rgb_info import (get_rgb_questions_answer, checkanswer)
# from data.multihop_info import (get_multihop_questions_answer,
# multihop_checkanswer)
from utils.llm_env import (
    OllamaEnv,
    EmbeddingEnv,
    # VllmEnv
)
from utils.rag_env import (
    GraphLLMEnv,
    #   VectorLLMEnv
)
from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB

import argparse

from llama_index.core.prompts.base import PromptTemplate
from llama_index.core.prompts.prompt_type import PromptType


def run(questions, answers, rag: RAG, name='rag'):

    # import random
    # random.seed(2000)
    # for id in random.sample(range(1, 300), 4):
    for id in range(300):
        rag.run_one(
            id,
            questions[id],
            answers[id],
            name,
        )

    current_datetime = datetime.datetime.now()
    datetime_string = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")

    # results = rag.save_results(f'./{name}-{datetime_string}.log')
    rag.save_results(f'./{name}-{datetime_string}.log')

    # vector_rag.save_results(f'./log/vector_rag-{datetime_string}.log')
    # hybrid_rag.save_results(f'./log/hybrid_rag-{datetime_string}.log')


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
    # "Given the context information and not prior knowledge, answer the query. Also, list the contextual information you used in your answer.\n"
    "Given the context information and not prior knowledge, answer the query. Note that answer the query directly without explanation. Also, list the contextual information you used in your answer.\n"
    "Query: {query}\n"
    "Answer:")

QA_graph_prompt_template = PromptTemplate(
    QA_graph_prompt,
    prompt_type=PromptType.SUMMARY,
)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Rag Workload")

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

    pruning = args.pruning

    print(f'pruning: {pruning}')

    entity_llm = OllamaEnv(llm_model_name='gemma:2b-instruct')
    # generate_llm = OllamaEnv(llm_model_name='llama2:7b')
    # llm_model_name = 'llama3:70b'
    llm_model_name = 'llama2:70b'
    generate_llm = OllamaEnv(llm_model_name=llm_model_name,
                             QA_graph_prompt_template=QA_graph_prompt_template)

    print(generate_llm.QA_graph_prompt_template)

    embed_model = EmbeddingEnv(embed_name=args.embed,
                               embed_batch_size=20,
                               device='cuda:1')

    print("generate_llm", generate_llm)
    print("entity_llm", entity_llm)

    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)

    db_name = 'rgb'
    graph_db = NebulaDB(db_name)
    vector_db = MilvusDB(db_name,
                         embed_model.dim,
                         store=True,
                         retriever=True,
                         similarity_top_k=args.vector_topk)

    questions, answers = get_rgb_questions_answer()
    rag_checkanswer = checkanswer

    graph_rag = GraphRAG(graph_db=graph_db,
                         graph_env=graph_env,
                         limit=-1,
                         pruning=pruning,
                         checkanswer=rag_checkanswer)

    run(questions, answers, graph_rag,
        f'{llm_model_name}_{pruning}_{args.dataset}')
    # num=4)
    # num=args.num)
