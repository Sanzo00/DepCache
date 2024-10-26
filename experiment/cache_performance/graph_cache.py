import datetime
from utils.rag import (
    RAG,
    GraphRAG,
    # VectorRAG, HybridRAG
)
from data.rgb_info import (get_rgb_questions_answer)
from utils import checkanswer
from data.multihop_info import (get_multihop_questions_answer,
                                multihop_checkanswer)
from utils.llm_env import (
    OllamaEnv,
    #    EmbeddingEnv,
    VllmEnv)
from utils.rag_env import (
    GraphLLMEnv, )
# from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB
import argparse
from tqdm import tqdm


def run(questions, answers, rag: RAG, name='rag', num=20):
    # import random
    # random.seed(2000)
    # for id in random.sample(range(1, 300), num):
    if num == -1:
        num = len(questions)

    for id in tqdm(range(num), "process questions"):
        rag.run_one(
            id,
            questions[id],
            answers[id],
            name,
        )

    current_datetime = datetime.datetime.now()
    datetime_string = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")
    from utils import create_dir
    create_dir('./log')
    suffix = '_cache' if rag.cache else ''
    rag.save_results(f'./log/{name}-{datetime_string}{suffix}.json')
    rag.save_results(f'./log/{name}{suffix}.json')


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
    parser.add_argument("--num", type=int, help="number question", default=-1)

    parser.add_argument("--vllm_memory",
                        type=float,
                        help="memory utilization of vllm",
                        default=0.80)
    parser.add_argument('--cache', action='store_true', help='')

    args = parser.parse_args()
    print(args)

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

    print("generate_llm", generate_llm)
    print("entity_llm", entity_llm)

    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)

    db_name = args.dataset
    graph_db = NebulaDB(db_name)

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
                         checkanswer=rag_checkanswer,
                         cache=args.cache)

    run(questions, answers, graph_rag, f'{args.dataset}', num=args.num)
