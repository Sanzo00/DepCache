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

import argparse
import json
# from utils.base import read_json
# import re

# from llama_index.core.prompts.base import PromptTemplate
# from llama_index.core.prompts.prompt_type import PromptType
from utils.base import create_dir

from data.squad_info import get_squad_info
# from data.multihop_info import get_multihop_questions_answer
from data.dragonball_info import get_dragonball_questions_answer
from data.webqsp import get_webqsp_questions_answers
from data.musique_info import get_musique_info
# import random
from utils import file_exist


def run(questions, answers, rag: RAG, log_file='rag'):

    # import random
    # random.seed(2000)
    # for id in random.sample(range(1, 300), 4):
    # for id in range(300):
    # for id in range(5):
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

    # vector_rag.save_results(f'./log/vector_rag-{datetime_string}.log')
    # hybrid_rag.save_results(f'./log/hybrid_rag-{datetime_string}.log')


QA_graph_prompt = (
    "You are an expert Q&A system that is trusted around the world. "
    "Always answer the query using the provided context information, and not prior knowledge. "
    "Some rules to follow:\n"
    "1. Never directly reference the given context in your answer.\n"
    "2. Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.\n"
    # "Context information is below.\n"
    "The following are knowledge sequence in max depth 2 in the form of `subject predicate, object, predicate_next_hop, object_next_hop ...` extracted based on key entities as subject:\n"

    # "The following are knowledge sequence in max depth 2 in the form of directed graph like:\n"
    # "`subject -[predicate]->, object, <-[predicate_next_hop]-, object_next_hop ...` extracted based on key entities as subject:\n"
    "---------------------\n"
    "{context}\n"
    "---------------------\n"
    # "Given the context information and not prior knowledge, answer the query. Note that only answer questions and explain what context information you used to answer, without any other explanation.\n"
    # "Given the context information and not prior knowledge, answer the query. Additionally, indicate how many pieces of contextual information were used in the answer and provide the specific content of that context in list form.\n"
    # "Given the context information and not prior knowledge, answer the query. Also, list the contextual information you used in your answer.\n"
    # "Given the context information and not prior knowledge, answer the query. Note that answer the query directly without explanation. Also, list the contextual information you used in your answer.\n"
    "Given the context information and not prior knowledge, answer the query. The answer to the question is a word or entity. If the provided information is insufficient to answer the question, respond 'Insufficient Information' Note that answer the query directly without explanation.\n"
    # "Also, list the contextual information you used in your answer.\n\n"
    "Also, list the knowledge sequence you used in your answer, start with 'Knowledge sequence used:'.\n\n"
    "Query: {query}\n"
    "Answer:")


def get_entities(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        triplets = json.load(file)
    l_entities = [str(x) for x, _, _ in triplets]
    r_entities = [str(x) for _, _, x in triplets]
    entities = set(l_entities + r_entities)
    print(f"entities {len(entities)}, triplets {len(triplets)}")
    return entities


def test_question(questions, answers, args):
    entity_llm = OllamaEnv(llm_model_name=args.entity)
    generate_llm = OllamaEnv(llm_model_name=args.generate,
                             QA_graph_prompt_template=QA_graph_prompt)

    print("generate_llm", generate_llm)
    print("entity_llm", entity_llm)
    print(f'QA template: {generate_llm.QA_graph_prompt_template}\n')

    graph_env = GraphLLMEnv(generate_llm=generate_llm, entity_llm=entity_llm)
    graph_db = NebulaDB(args.db)
    graph_rag = GraphRAG(graph_db=graph_db,
                         graph_env=graph_env,
                         limit=-1,
                         pruning=pruning,
                         checkanswer=checkanswer)
    #  checkanswer=rag_checkanswer)

    run(questions, answers, graph_rag,
        f'{args.generate}_{pruning}_{args.dataset}')

    # test_question(
    #     questions=[
    #         "Where was the location of the 2003 Rose revolution?",
    #     ],
    #     answers=[
    #         ['Georgia']
    #     ],
    #     args=args
    # )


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

    parser.add_argument("--pruning", type=int, help="", default=10)
    parser.add_argument("--limit", type=int, help="", default=5)
    parser.add_argument("--entnum", type=int, help="", default=10)
    # parser.add_argument("--vllm_memory",
    #                     type=float,
    #                     help="memory utilization of vllm",
    #                     default=0.80)
    # parser.add_argument("--vector_topk",
    #                     type=int,
    #                     help="chunks number of vector retrieve",
    #                     default=3)

    args = parser.parse_args()
    if not args.db:
        args.db = args.dataset
    print(args)

    pruning = args.pruning

    if args.dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
    elif args.dataset == 'multihop':
        # questions, _ = get_multihop_questions_answer()
        # questions, answers = get_multihop_questions_answer()
        questions, answers = get_multihop_infer_questions_answer()
    elif args.dataset == 'dragonball':
        questions, answers = get_dragonball_questions_answer()
    elif args.dataset == 'webqsp':
        questions, answers = get_webqsp_questions_answers(name='validation')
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

    all_entities = get_entities(
        f'/home/yuanh/rag-cache/data/triplets/{args.dataset}_triplets.json')

    if args.num != -1 and len(questions) > args.num:
        sample_idx = generate_sample_idx(len(questions), args.num)
        questions = [questions[idx] for idx in sample_idx]
        answers = [answers[idx] for idx in sample_idx]
        print(f"sample {args.num} questions and answers")

    # questions = questions[113:114]
    # answers = answers[113:114]
    # Run graphrag to get the log file in json format

    # log_file = f'./log/{args.generate}_{pruning}_{args.dataset}.json'
    log_file = f'./log/{args.dataset}_ent{args.entnum}_limit{args.limit}_pruning{pruning}_{args.generate}.json'

    if file_exist(log_file):
        print(f'{log_file} is exist.')
    else:
        entity_llm = OllamaEnv(llm_model_name=args.entity)
        generate_llm = OllamaEnv(llm_model_name=args.generate,
                                 QA_graph_prompt_template=QA_graph_prompt,
                                 port=11435)

        print("generate_llm", generate_llm)
        print("entity_llm", entity_llm)
        print(f'QA template: {generate_llm.QA_graph_prompt_template}\n')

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
