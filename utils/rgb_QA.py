import argparse
from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
from utils.llm_env import OllamaEnv
# from llama_index.core.utils import print_text
from utils.rag import VectorRAG, GraphRAG, HybridRAG
from utils.base import get_date_now
from data.rgb_info import (
    # get_rgb_questions_answer,
    checkanswer,
    # get_accuracy,
    get_rgb_info,
)

from utils.llm_env import VllmEnv

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--llm',
                        default='llama3:8b',
                        type=str,
                        help='llm, e.g. (llama2:7b, llama2:13b...)',
                        required=True)

    parser.add_argument(
        '--port',
        default=11434,
        type=int,
        help='ollama serve port',
    )

    parser.add_argument(
        '--db',
        default='rgb',
        type=str,
    )

    parser.add_argument(
        '--idx',
        default=None,
        type=int,
    )

    parser.add_argument(
        '--cuda',
        default=0,
        type=int,
    )

    parser.add_argument('--enable_reuse', action='store_true', help='')
    parser.add_argument('--enable_prefix', action='store_true', help='')

    args = parser.parse_args()

    db_name = args.db

    if 'vllm_' in args.llm:
        # os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        # os.environ["VLLM_LOGGING_LEVEL"] = "WARN"
        llm_env = VllmEnv(
            llm_mode_name=args.llm,
            #   max_tokens=2048,
            max_tokens=100,
            tensor_parallel=1,
            enable_reuse=args.enable_reuse,
            enable_prefix=args.enable_prefix,
            memory_utilization=0.7,
            logging_level='WARN',
            cuda_visible_devices=args.cuda)
    else:
        llm_env = OllamaEnv(llm_mode_name=args.llm, port=args.port)

    data_file = '/home/hdd/dataset/kg-data/rgb/en_generate.json'

    # Example usage:
    questions, answers, ids = get_rgb_info('query',
                                           'answer',
                                           'id',
                                           data_file=data_file)

    if args.idx:
        questions, answers, ids = questions[0:args.idx], answers[
            0:args.idx], ids[0:args.idx]

    print(f'questions: {len(questions)}, answers: {len(answers)}')

    graph_retrieve_limit = 30

    graph_db = NebulaDB(db_name)
    # graph_rag = GraphRAG(graph_db=graph_db,
    #                      questions=questions,
    #                      llm_env=llm_env,
    #                      limit=graph_retrieve_limit)

    graph_rag = GraphRAG(
        graph_db=graph_db,
        llm_env=llm_env,
        limit=-1,
        pruning=30,
        checkanswer=checkanswer,
    )

    vector_db = MilvusDB(db_name,
                         llm_env.dim,
                         store=True,
                         retriever=True,
                         server_port="19530")
    vector_rag = VectorRAG(vector_db=vector_db,
                           llm_env=llm_env,
                           checkanswer=checkanswer)

    hybrid_rag = HybridRAG(vector_rag=vector_rag,
                           graph_rag=graph_rag,
                           llm_env=llm_env,
                           combine_mode='OR',
                           checkanswer=checkanswer)

    for question, answer, id in zip(questions, answers, ids):
        graph_rag.run_one(
            id,
            question,
            answer,
            "graph_rag",
        )
        # vector_rag.run_one(id,
        #                     question,
        #                     answer,
        #                     "vector_rag",
        #                     )
        # hybrid_rag.run_one(id,
        #                     question,
        #                     answer,
        #                     "hybrid_rag",
        #                     )

    graph_rag.save_results(f'./log/graph_rag-{get_date_now()}.log')
    # vector_rag.save_results(f'./log/vector_rag-{get_date_now()}.log')
    # hybrid_rag.save_results(f'./log/hybrid_rag-{get_date_now()}.log')

    # get_accuracy(graph_rag.run_labels, info="graph_rag")
    # get_accuracy(vector_rag.run_labels, info="vector_rag")
    # get_accuracy(hybrid_rag.run_labels, info="hybrid_rag")
