import datetime
from utils.rag import RAG, GraphRAG, VectorRAG, HybridRAG
from data.rgb_info import (get_rgb_questions_answer, checkanswer)
from data.multihop_info import (get_multihop_questions_answer,
                                multihop_checkanswer)
from utils.llm_env import OllamaEnv, EmbeddingEnv, VllmEnv
from utils.rag_env import GraphLLMEnv, VectorLLMEnv
from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB
import argparse


def run(questions, answers, rag: RAG, name='rag', num=20):

    import random
    random.seed(2000)

    for id in random.sample(range(1, 300), num):
        rag.run_one(
            id,
            questions[id],
            answers[id],
            name,
        )

    current_datetime = datetime.datetime.now()
    datetime_string = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")

    rag.save_results(f'./log/{name}-{datetime_string}.log')
    # vector_rag.save_results(f'./log/vector_rag-{datetime_string}.log')
    # hybrid_rag.save_results(f'./log/hybrid_rag-{datetime_string}.log')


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

    # entity_llm = OllamaEnv(llm_model_name=args.entity, port=11434)

    # if args.entity == args.generate or 'vllm' in args.generate:
    if 'vllm' in args.entity:
        entity_llm = VllmEnv(llm_model_name=args.entity,
                             tensor_parallel=2,
                             memory_utilization=args.vllm_memory)
    else:
        entity_llm = OllamaEnv(llm_model_name=args.entity)

    if 'vllm' in args.generate:
        if args.generate == args.entity:
            generate_llm = entity_llm
        else:
            generate_llm = VllmEnv(llm_model_name=args.generate,
                                   tensor_parallel=2,
                                   memory_utilization=args.vllm_memory)
    else:
        generate_llm = OllamaEnv(llm_model_name=args.generate)

    embed_model = EmbeddingEnv(embed_name=args.embed,
                               embed_batch_size=20,
                               device='cuda:1')

    print("generate_llm", generate_llm)
    print("entity_llm", entity_llm)
    print("embed_model", embed_model)

    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)

    vector_env = VectorLLMEnv(generate_llm=generate_llm,
                              embed_model=embed_model)

    db_name = args.dataset
    graph_db = NebulaDB(db_name)
    vector_db = MilvusDB(db_name,
                         embed_model.dim,
                         store=True,
                         retriever=True,
                         similarity_top_k=args.vector_topk)

    if args.dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
        rag_checkanswer = checkanswer
    elif args.dataset == 'multihop':
        questions, answers = get_multihop_questions_answer()
        rag_checkanswer = multihop_checkanswer

    graph_rag = GraphRAG(graph_db=graph_db,
                         graph_env=graph_env,
                         limit=-1,
                         pruning=30,
                         checkanswer=rag_checkanswer)
    # run(graph_rag, 'graph_rag', num=args.num)

    vector_rag = VectorRAG(vector_db=vector_db,
                           vector_env=vector_env,
                           checkanswer=rag_checkanswer)

    # run(vector_rag, 'vector_rag', num=args.num)

    hybrid_rag = HybridRAG(vector_rag=vector_rag,
                           graph_rag=graph_rag,
                           combine_mode='OR',
                           checkanswer=rag_checkanswer)

    run(questions,
        answers,
        hybrid_rag,
        f'hybrid_rag_{args.dataset}',
        num=args.num)
