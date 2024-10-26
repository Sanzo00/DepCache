# import datetime
from utils.rag import (
    RAG,
    GraphRAG,
    # VectorRAG, HybridRAG
)
# from transformers import AutoTokenizer
from data.rgb_info import get_rgb_questions_answer
from utils import checkanswer
from data.multihop_info import (
    # get_multihop_questions_answer,
    #                             multihop_checkanswer,
    get_multihop_infer_questions_answer)
from utils.llm_env import (
    OllamaEnv,
    # EmbeddingEnv,
    # VllmEnv
)
from utils.rag_env import (
    GraphLLMEnv,
    #   VectorLLMEnv
)
from utils.base import get_date_now
from utils.base import generate_sample_idx
# from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB
from llama_index.core.utils import print_text

import argparse
# import json
# from utils.base import read_json
# import re

# from llama_index.core.prompts.base import PromptTemplate
# from llama_index.core.prompts.prompt_type import PromptType
from utils.base import create_dir

from data.squad_info import get_squad_info
# from data.multihop_info import get_multihop_questions_answer
from data.dragonball_info import get_dragonball_questions_answer
from data.musique_info import get_musique_info
# import random
from utils import file_exist


def run(questions, answers, rag: RAG, log_file='rag'):

    assert len(questions) == len(answers)
    log_time = get_date_now()
    create_dir('./log')
    for id in range(len(questions)):
        rag.run_one(
            id,
            questions[id],
            answers[id],
            'graphrag',
        )
        if id > 3:
            rag.save_results(f'{log_file}-{log_time}')
    run_logs = rag.save_results(log_file)
    return run_logs


# def get_entities(filename):
#     with open(filename, 'r', encoding='utf-8') as file:
#         triplets = json.load(file)
#     l_entities = [str(x) for x, _, _ in triplets]
#     r_entities = [str(x) for _, _, x in triplets]
#     entities = set(l_entities + r_entities)
#     print(f"entities {len(entities)}, triplets {len(triplets)}")
#     return entities

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Rag Workload")

    parser.add_argument("--generate",
                        type=str,
                        help="generate model",
                        default='llama3.1:70b')
    # default='llama2:70b')
    parser.add_argument("--entity",
                        type=str,
                        help="extract entity model (for GraphRAG)",
                        default='gemma:2b-instruct')
    # default='llama3.2:1b')

    parser.add_argument("--embed",
                        type=str,
                        help="embedding model",
                        default='BAAI/bge-large-en-v1.5')
    parser.add_argument("--dataset", type=str, help="dataset", default='rgb')
    parser.add_argument("--db", type=str, help="database", default=None)
    parser.add_argument("--num", type=int, help="number question", default=-1)

    parser.add_argument("--pruning", type=int, help="", default=0)
    parser.add_argument("--limit", type=int, help="", default=5)
    parser.add_argument("--entnum", type=int, help="", default=10)

    args = parser.parse_args()
    if not args.db:
        args.db = args.dataset
    print(args)

    if args.dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
    elif args.dataset == 'multihop':
        # questions, _ = get_multihop_questions_answer()
        # questions, answers = get_multihop_questions_answer()
        questions, answers = get_multihop_infer_questions_answer()
    elif args.dataset == 'dragonball':
        questions, answers = get_dragonball_questions_answer()

    elif args.dataset == 'squad':
        # _, questions, answers = get_squad_info(name='train')
        _, questions, answers = get_squad_info(name='dev', num=1)
        questions = [q for qs in questions for q in qs]
        answers = [[q] for qs in answers for q in qs]
    elif args.dataset == 'musique':
        # _, questions, answers = get_musique_info()
        # train 19938; dev 2417;
        _, questions, answers = get_musique_info(name='dev', num=150)
        answers = [[q] for q in answers]
        # for q in answers:
        #     assert isinstance(q[0], str)
    else:
        raise NotImplementedError
    # print(questions[0])
    # print(answers[0])
    print(f'question {len(questions)}, answers {len(answers)}')
    # questions = questions[:5]
    # answers = answers[:5]

    # all_entities = get_entities(
    #     f'/home/yuanh/rag-cache/data/triplets/{args.dataset}_triplets.json')

    if args.num > 0 and len(questions) > args.num:
        sample_idx = generate_sample_idx(len(questions), args.num)
        questions = [questions[idx] for idx in sample_idx]
        answers = [answers[idx] for idx in sample_idx]
        print(f"sample {args.num} questions and answers")

    # log_file = f'./log/{args.generate}_{pruning}_{args.dataset}.json'
    log_file = f'./log/{args.dataset}_ent{args.entnum}_limit{args.limit}_pruning{args.pruning}_{args.generate}.json'
    log_file = log_file.replace(':', '_')
    print(f'log_file: {log_file}')

    if file_exist(log_file):
        print(f'{log_file} is exist.')
    else:
        entity_llm = OllamaEnv(llm_model_name=args.entity)
        generate_llm = OllamaEnv(llm_model_name=args.generate, port=11435)

        print_text(f'QA template: {generate_llm.QA_graph_prompt_template}\n',
                   color='yellow')

        graph_env = GraphLLMEnv(generate_llm=generate_llm,
                                entity_llm=entity_llm)
        graph_db = NebulaDB(args.db)
        graph_rag = GraphRAG(
            graph_db=graph_db,
            graph_env=graph_env,
            limit=args.limit,
            embedding_match_num=args.entnum,
            #  pruning=0,
            pruning=args.pruning,
            checkanswer=checkanswer)

        run_logs = run(questions, answers, graph_rag, log_file)
