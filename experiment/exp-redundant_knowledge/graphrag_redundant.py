# import datetime
from utils.rag import (
    RAG,
    GraphRAG,
    # VectorRAG, HybridRAG
)
import numpy as np
from transformers import AutoTokenizer
from data.rgb_info import (get_rgb_questions_answer, checkanswer)
# from data.multihop_info import (get_multihop_questions_answer,
# multihop_checkanswer)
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
# from database.milvus import MilvusDB
from database.nebulagraph import NebulaDB

import argparse
import json
from utils.base import read_json
import re

# from llama_index.core.prompts.base import PromptTemplate
# from llama_index.core.prompts.prompt_type import PromptType
from utils.base import create_dir

from data.squad_info import get_squad_info
from data.multihop_info import get_multihop_questions_answer
from data.musique_info import get_musique_info
import random


def run(questions, answers, rag: RAG, name='rag'):

    # import random
    # random.seed(2000)
    # for id in random.sample(range(1, 300), 4):
    # for id in range(300):
    # for id in range(5):
    assert len(questions) == len(answers)

    create_dir('./log')
    for id in range(len(questions)):
        rag.run_one(
            id,
            questions[id],
            answers[id],
            name,
        )
        if id > 3:
            rag.save_results(f'./log/{name}-{get_date_now()}.json')
    run_logs = rag.save_results(f'./log/{name}.json')

    return run_logs

    # vector_rag.save_results(f'./log/vector_rag-{datetime_string}.log')
    # hybrid_rag.save_results(f'./log/hybrid_rag-{datetime_string}.log')


QA_graph_prompt = (
    "You are an expert Q&A system that is trusted around the world. "
    "Always answer the query using the provided context information, and not prior knowledge. "
    "Some rules to follow:\n"
    "1. Never directly reference the given context in your answer.\n"
    "2. Avoid statements like 'Based on the context, ...' or 'The context information ...' or anything along those lines.\n"
    "Context information is below.\n"
    # "The following are knowledge sequence in max depth 2 in the form of directed graph like:\n"
    # "`subject -[predicate]->, object, <-[predicate_next_hop]-, object_next_hop ...` extracted based on key entities as subject:\n"
    "---------------------\n"
    "{context}\n"
    "---------------------\n"
    # "Given the context information and not prior knowledge, answer the query. Note that only answer questions and explain what context information you used to answer, without any other explanation.\n"
    # "Given the context information and not prior knowledge, answer the query. Additionally, indicate how many pieces of contextual information were used in the answer and provide the specific content of that context in list form.\n"
    # "Given the context information and not prior knowledge, answer the query. Also, list the contextual information you used in your answer.\n"
    "Given the context information and not prior knowledge, answer the query. Note that answer the query directly without explanation. Also, list the contextual information you used in your answer.\n"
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


def encode(text, tokenizer: AutoTokenizer, add_special_tokens=True):
    # Encode the text using the tokenizer, with optional special tokens
    return tokenizer.encode(text, add_special_tokens=add_special_tokens)


def parse_contextual_info(response):
    # Search for the contextual information section in the response
    match = re.search(r'Contextual information used:\n([\s\S]*?)(?:\n{2,}|\Z)',
                      response, re.IGNORECASE)
    if not match:
        match = re.search(
            r'Used Contextual Information:\n([\s\S]*?)(?:\n{2,}|\Z)', response,
            re.IGNORECASE)

    # match = re.search(r':\n([\s\S]*?)(?:\n{2,}|\Z)',
    #                   response, re.IGNORECASE)

    if not match:
        return []  # Return an empty list if no match is found

    info_text = match.group(1)

    # Extract list items using regular expressions for numbered and bulleted lists
    info_list = re.findall(r'^\d+\.\s*(.*?)(?:\n|$)', info_text, re.MULTILINE)
    info_list += re.findall(r'[-*]\s*(.*?)(?:\n|$)', info_text)

    # Clean each item by removing non-alphanumeric characters from the start and end
    return [re.sub(r'^\W+|\W+$', '', item.strip()) for item in info_list]


def redundant_generate(file_path):
    # Load JSON data from the specified file

    # with open(file_path, 'r') as file:
    #     data = json.load(file)

    data = read_json(file_path=file_path)[1:]

    redundanta_info = {}
    # used_information_rate = []
    # used_word_rates = []

    for item in data:
        # Extract necessary fields with default values
        id = item.get('id', None)
        label = item.get('label', [])
        response = item.get('response', '')
        nodes_text = item.get('nodes_text', '')

        # Skip items with empty or invalid labels
        if not label or 0 in label or len(nodes_text) == 0:
            continue

        # Parse contextual information from the response
        contextual_info = parse_contextual_info(response)
        contextual_info_str = ', '.join(contextual_info)
        # print(len(contextual_info_str), contextual_info_str)

        no_other_word = True
        for contextual in contextual_info:
            if contextual not in nodes_text[0]:
                # print('illegel contextual:', contextual)
                no_other_word = False
                break
        if not no_other_word:
            continue

        n_informations = len(nodes_text[0].split(','))
        # used_information_rate.append(len(contextual_info) / n_informations)
        used_word_rate = len(contextual_info_str) / len(nodes_text[0])
        used_kg_seqs_rate = len(contextual_info) / n_informations
        print(
            f'used_word_rate: {used_word_rate:.3f}, use_kg_rate: {used_kg_seqs_rate:.3f}',
        )
        # used_information_rate.append(used_word_rate)
        # Append the processed result to the redundanta_info list
        # redundanta_info[id] = 1 - len(contextual_info) / n_informations
        redundanta_info[id] = 1 - used_word_rate
        # exit(0)

    print(f"parse {len(redundanta_info)} number question.")
    # correct_question_rate = len(redundanta_info) / len(data)
    # redundant_ratio = 1 - np.mean(used_information_rate)
    # print(
    #     f"Correct question: {len(redundanta_info)}/{len(data)} = {correct_question_rate:.4f}"
    # )
    # print(
    #     f"Redundant ratio of {len(redundanta_info)} questions: {redundant_ratio:.4f}")

    return redundanta_info


def redundant_retrieve(entities, file_path):
    id_keywords = {}

    # parse the keywords of each question

    # keyword_str = parse_str(file_path, start='subjs: [', end=']')

    log_json = read_json(file_path=file_path)

    for id, data in enumerate(log_json[1:]):
        keyword_list = data['entities']
        id_keywords[id] = set(keyword_list) & entities
        # print(id, set(keyword_list) & entities)

    # filter unused kyewords
    # for id, keyword in enumerate(keyword_str):
    #     keyword_list = keyword.split(', ')
    #     keyword_list = [keyword.strip("'") for keyword in keyword_list]
    #     id_keywords[id] = set(keyword_list) & entities

    # compute redundant keywords rate of each question
    id_redundant_retrieve = {}
    retrieved_keyword = set()
    for id, keyword in id_keywords.items():
        redundant_retrieve = retrieved_keyword & keyword
        id_redundant_retrieve[id] = len(redundant_retrieve) / len(keyword)
        retrieved_keyword.update(keyword)
        # print(id_redundant_retrieve[id], redundant_retrieve)
    # print(id_redundant_retrieve)
    return id_redundant_retrieve


def get_runtime(file_path):

    data = read_json(file_path)
    # with open(file_path, 'r', encoding='utf-8') as file:
    #     data = json.load(file)
    # llama_tokenizer = AutoTokenizer.from_pretrained(
    #     '/home/hdd/model/LLama-2-13b-hf')

    llama_tokenizer = AutoTokenizer.from_pretrained(
        '/home/hdd/model/LLama-2-7b-chat-hf')
    # 'meta-llama/Llama-3.1-70B')

    # correct_num = 0
    # skip_num = 0
    results = []
    for item in data:
        if 'label' not in item or 0 in item['label']:
            continue

        # correct_num += 1

        # label = item.get('label', None)
        graph_query = item.get('retrieve_graph_query', None)
        retrieve = item.get('retrieve_sum', None)
        # prompt_len = item.get('prompt_len', None)

        response: str = item.get('response', None)
        # generate = item.get('generate', None)
        # generate_time = item.get('generate_time', None)
        prefill_time = item.get('prefill_time', None)
        decode_time = item.get('decode_time', None)
        generate_len = item.get('generate_len', None)
        id = item.get('id', None)

        if 'contextual information used' in response.lower():
            explain_pos = response.lower().find('contextual information used')
            explain_stences = response[explain_pos:]
        elif 'used contextual information:' in response.lower():
            explain_pos = response.lower().find('used contextual information:')
            explain_stences = response[explain_pos:]
        else:
            continue

        generate_token = encode(response,
                                llama_tokenizer,
                                add_special_tokens=True)
        assert abs(len(generate_token) -
                   generate_len) <= 5, f'{len(generate_token)} {generate_len}'

        explain_token = encode(explain_stences,
                               llama_tokenizer,
                               add_special_tokens=False)

        generate_token_len = len(generate_token)
        explain_token_len = len(explain_token)

        redundant_decode_time = decode_time * explain_token_len / generate_token_len

        # actual_decode_rate = (1 - explain_token_len / generate_token_len)
        # actual_decode_time = decode_time * actual_decode_rate
        # actual_generate_time = prefill_time + actual_decode_time

        results.append({
            'id': id,
            'retrieve': retrieve,
            'graph_query': graph_query,
            # 'generate_time': actual_generate_time,
            'prefill_time': prefill_time,
            'decode_time': decode_time,
            'redundant_decode_time': redundant_decode_time,
            # 'actual_decode_time': actual_decode_time,
        })

    # # 格式化输出
    # formatted_results = json.dumps(results, indent=4)
    # print(formatted_results)

    return results


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Rag Workload")

    parser.add_argument(
        "--generate",
        type=str,
        help="generate model",
        # default='llama3.1:70b')
        default='llama2:70b')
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

    parser.add_argument("--pruning", type=int, help="", default=30)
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
        rag_checkanswer = checkanswer
    elif args.dataset == 'multihop':
        questions, _ = get_multihop_questions_answer()
    elif args.dataset == 'squad':
        _, questions, _ = get_squad_info(name='train')
        questions = [q for qs in questions for q in qs]
    elif args.dataset == 'musique':
        _, questions, _ = get_musique_info()
    else:
        raise NotImplementedError

    all_entities = get_entities(
        f'/home/yuanh/rag-cache/data/triplets/{args.dataset}_triplets.json')

    if args.num != -1 and len(questions) > args.num:
        random.seed(2000)
        idx = list(range(len(questions)))
        sample_idx = random.sample(idx, args.num)
        questions = [questions[idx] for idx in sample_idx]
        answers = [answers[idx] for idx in sample_idx]
        print(f"sample {args.num} questions and answers")

    # questions = questions[113:114]
    # answers = answers[113:114]

    # Run graphrag to get the log file in json format

    log_file = f'./log/{args.generate}_{pruning}_{args.dataset}.json'
    from utils.base import file_exist

    if not file_exist(log_file):
        entity_llm = OllamaEnv(llm_model_name=args.entity)
        generate_llm = OllamaEnv(llm_model_name=args.generate,
                                 QA_graph_prompt_template=QA_graph_prompt)

        print("generate_llm", generate_llm)
        print("entity_llm", entity_llm)
        print(f'QA template: {generate_llm.QA_graph_prompt_template}\n')

        graph_env = GraphLLMEnv(generate_llm=generate_llm,
                                entity_llm=entity_llm)
        graph_db = NebulaDB(args.db)
        graph_rag = GraphRAG(graph_db=graph_db,
                             graph_env=graph_env,
                             limit=-1,
                             pruning=pruning,
                             checkanswer=rag_checkanswer)

        run_logs = run(questions, answers, graph_rag,
                       f'{args.generate}_{pruning}_{args.dataset}')

    # Parse the log file
    redundant_retrieve_info = redundant_retrieve(all_entities, log_file)
    redundant_generate_info = redundant_generate(log_file)

    runtime_info = get_runtime(log_file)
    # exit(0)

    run_times = []
    graph_query_times = []
    prefill_times = []
    generate_times = []
    decode_times = []
    retrieve_times = []
    redundant_retrieve_times = []
    redundant_generate_times = []

    for item in runtime_info[3:]:
        id = item.get('id', None)
        retrieve_time = item.get('retrieve', None)
        graph_query_time = item.get('graph_query', None)

        decode_time = item.get('decode_time', None)
        redundant_decode_time = item.get('redundant_decode_time', None)

        prefill_time = item.get('prefill_time', None)

        # actual_decode_time = item.get('actual_decode_time', None)
        # print(id, redundant_generate_info[id])
        if id not in redundant_generate_info or id not in redundant_retrieve_info:
            continue
        # assert id in redundant_generate_info, id
        # assert id in redundant_retrieve_info, id

        redundant_prefill_time = prefill_time * redundant_generate_info[id]
        redundant_graph_query = graph_query_time * redundant_retrieve_info[id]

        generate_time = prefill_time + decode_time - redundant_decode_time
        actual_run_time = generate_time + retrieve_time
        run_times.append(actual_run_time)
        graph_query_times.append(graph_query_time)
        prefill_times.append(prefill_time)
        decode_times.append(decode_time - redundant_decode_time)
        retrieve_times.append(retrieve_time)
        generate_times.append(generate_time)
        redundant_retrieve_times.append(redundant_graph_query)
        redundant_generate_times.append(redundant_prefill_time)

    avg_runtime = np.average(run_times)
    avg_retrieve_time = np.average(retrieve_times)
    avg_prefill_time = np.average(prefill_times)
    avg_decode_time = np.average(decode_times)
    avg_generate_time = np.average(generate_times)
    avg_graph_query_time = np.average(graph_query_times)
    avg_redundant_retrieve = np.average(redundant_retrieve_times)
    avg_redundant_generate = np.average(redundant_generate_times)
    print(f"parse {len(run_times)} questions.")
    print(f"avg_runtime: {avg_runtime:.3f}")
    print(f"avg_retrieve_time: {avg_retrieve_time:.3f}")
    print(f"avg_generate_time: {avg_generate_time:.3f}")
    print(f"avg_prefill_time: {avg_prefill_time:.3f}")
    print(f"avg_decode_time: {avg_decode_time:.3f}")
    print(f"avg_graph_query_time: {avg_graph_query_time:.3f}")
    print(
        f"avg_redundant_retrieve: {avg_redundant_retrieve:.3f}, avg_redundant_generate: {avg_redundant_generate:.3f}"
    )
