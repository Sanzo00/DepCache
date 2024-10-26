# import datetime
import numpy as np
from transformers import AutoTokenizer
# from data.rgb_info import get_rgb_questions_answer
# from utils import checkanswer
# from data.multihop_info import (get_multihop_questions_answer,
# multihop_checkanswer)
# from utils.base import get_date_now
# from database.milvus import MilvusDB
# from database.nebulagraph import NebulaDB
from database.nebulagraph import NebulaDB
from tqdm import tqdm
import argparse
import json
from utils import read_json
import re
import time

# from database.entitiesdb import EntitiesDB
# from llama_index.core.prompts.base import PromptTemplate
# from llama_index.core.prompts.prompt_type import PromptType
# from utils.base import create_dir

# from data.squad_info import get_squad_info
# from data.multihop_info import get_multihop_questions_answer
# from data.musique_info import get_musique_info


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

    for match_word in [
            'Knowledge sequence used:', 'Contextual information used:',
            'Used Contextual Information:'
    ]:

        match = re.search(rf'{match_word}\n([\s\S]*?)(?:\n{2,}|\Z)', response,
                          re.IGNORECASE)
        if match:
            break

    if not match:
        return []  # Return an empty list if no match is found

    info_text = match.group(1)

    # Extract list items using regular expressions for numbered and bulleted lists
    info_list = re.findall(r'^\d+\.\s*(.*?)(?:\n|$)', info_text, re.MULTILINE)
    info_list += re.findall(r'[-*]\s*(.*?)(?:\n|$)', info_text)

    # Clean each item by removing non-alphanumeric characters from the start and end
    return [re.sub(r'^\W+|\W+$', '', item.strip()) for item in info_list]


def redundant_generate_locality(file_path):
    id_hitrate = {}
    history_kg_seqs = set()
    log_json = read_json(file_path=file_path)
    for id, data in enumerate(log_json[1:]):
        knowledge_sequence = data['knowledge_sequence']
        # knowledge_sequence_str = '\n'.join(knowledge_sequence)
        # knowledge_sequence_len = len(knowledge_sequence_str)
        hit_seqs_len = 0
        all_seqs_len = 0
        for seq in knowledge_sequence:
            all_seqs_len += len(seq)
            if seq in history_kg_seqs:
                hit_seqs_len += len(seq)
        history_kg_seqs.update(knowledge_sequence)
        id_hitrate[id] = hit_seqs_len / all_seqs_len
        # print(id, id_hitrate[id])
    # print(len(id_hitrate))
    # print(np.average(list(id_hitrate.values())))
    return id_hitrate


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
        if not label or len(nodes_text) == 0:
            continue

        if 0 in label:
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
        used_kg_seqs_rate = len(contextual_info) / n_informations  #noqa F841
        # print(
        #     f'used_word_rate: {used_word_rate:.3f}, use_kg_rate: {used_kg_seqs_rate:.3f}',
        # )
        # used_information_rate.append(used_word_rate)
        # Append the processed result to the redundanta_info list
        # redundanta_info[id] = 1 - len(contextual_info) / n_informations
        redundanta_info[id] = 1 - used_word_rate
        # exit(0)

    print(f"redundant generate: parse {len(redundanta_info)} number question.")
    # correct_question_rate = len(redundanta_info) / len(data)
    # redundant_ratio = 1 - np.mean(used_information_rate)
    # print(
    #     f"Correct question: {len(redundanta_info)}/{len(data)} = {correct_question_rate:.4f}"
    # )
    # print(
    #     f"Redundant ratio of {len(redundanta_info)} questions: {redundant_ratio:.4f}")

    return redundanta_info


def read_question_entities(dataset, method='embedding', limit=10):
    if method == 'llm':
        json_file = f'./log/{dataset}_gemma:2b-instruct_question_entities.json'
    else:
        json_file = f'./log/{dataset}_embedding_{limit}_question_entities.json'
    assert file_exist(json_file)
    data = read_json(json_file)
    return data


def redundant_retrieve(entities, file_path):
    id_keywords = {}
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
    for id, keywords in id_keywords.items():
        redundant_retrieve = retrieved_keyword & keywords
        if len(keywords) == 0:
            continue
        id_redundant_retrieve[id] = len(redundant_retrieve) / len(keywords)
        retrieved_keyword.update(keywords)
    return id_redundant_retrieve


# retrieve entities and unique entities
def retrieve_entities(entities, file_path):
    log_json = read_json(file_path=file_path)
    retrieve_entities_ = []
    unique_entities_ = []

    entities_st = set()

    for id, data in enumerate(log_json[1:]):
        r_entities = set(data['entities']) & entities
        retrieve_entities_.append(list(r_entities))
        unique_entities_.append(r_entities - entities_st)
        entities_st.update(data['entities'])
    return retrieve_entities_, unique_entities_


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
        if 'label' not in item:
            continue

        # if 0 in item['label']:
        #     continue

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

        for match_word in [
                'Knowledge sequence used:', 'Contextual information used:',
                'Used Contextual Information:'
        ]:
            if match_word.lower() in response.lower():
                explain_pos = response.lower().find(match_word.lower())
                explain_stences = response[explain_pos:]
                break

        generate_token = encode(  # noqa F841
            response, llama_tokenizer, add_special_tokens=True)

        explain_token = encode(  # noqa F841
            explain_stences,
            llama_tokenizer,
            add_special_tokens=False)

        # TODO(sanzo): use llm model to compute the token length
        # generate_token_len = len(generate_token)
        # explain_token_len = len(explain_token)
        # assert abs(len(generate_token) -
        #            generate_len) <= 5, f'{len(generate_token)} {generate_len}'

        generate_token_len = generate_len
        explain_token_len = generate_len * len(explain_stences) / len(response)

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


def parse_redundant_retrieve(db_name, all_entities, log_file):
    # redundant_retrieve_info = redundant_retrieve(all_entities, log_file)
    data = read_json(log_file)
    graph_query_time_log = [item['retrieve_graph_query'] for item in data[1:]]

    entitie_access_list, unique_entitie_access_list = retrieve_entities(
        all_entities, log_file)

    graph_query_time = []
    graph_query_time_unique = []

    graph_query_file = f'./log/{db_name}_unique_graph_query_time.json'
    if file_exist(graph_query_file):
        graph_query_json = read_json(graph_query_file)
        graph_query_time = graph_query_json['graph_query_time']
        graph_query_time_unique = graph_query_json['graph_query_time_unique']
    else:
        graph_db = NebulaDB(db_name)
        # warn-up
        for i in range(3):
            graph_db.get_rel_map(entities=['Elon musk'],
                                 depth=2,
                                 limit=1000000)

        for entities in tqdm(entitie_access_list,
                             "retrieve entities from graph database"):
            time_cost = -time.time()
            graph_db.get_rel_map(entities=entities, depth=2, limit=1000000)
            graph_query_time.append(time_cost + time.time())

        for entities in tqdm(unique_entitie_access_list,
                             "retrieve unique entities from graph database"):
            time_cost = -time.time()
            graph_db.get_rel_map(entities=entities, depth=2, limit=1000000)
            graph_query_time_unique.append(time_cost + time.time())
        from utils import save_to_json
        graph_query_json = {
            'graph_query_time': graph_query_time,
            'graph_query_time_unique': graph_query_time_unique,
        }
        save_to_json(graph_query_file, graph_query_json)

    graph_query_time = np.array(graph_query_time)
    graph_query_time_log = np.array(graph_query_time_log)
    graph_query_time_unique = np.array(graph_query_time_unique)

    # diff_query_time = graph_query_time_log - graph_query_time_unique
    # print(min(diff_query_time), max(diff_query_time), np.var(diff_query_time))

    # diff_query_time = graph_query_time_log - graph_query_time
    # print(min(diff_query_time), max(diff_query_time), np.var(diff_query_time))

    # redundanta_query_time = graph_query_time_log - graph_query_time_unique

    # idx = -1
    # idx_redundant_graph_query_time = {}

    # for one_diff_time, one_redundant_time in zip(diff_query_time, redundanta_query_time):
    #     idx += 1
    #     if abs(one_diff_time) > 0.1:
    #         continue
    #     idx_redundant_graph_query_time[idx] = one_redundant_time

    # print(len(idx_redundant_graph_query_time))

    graph_redundant_rate = (graph_query_time -
                            graph_query_time_unique) / graph_query_time

    idx_redundant_graph_query_time = {
        id: rate
        for id, rate in enumerate(graph_redundant_rate)
    }

    return idx_redundant_graph_query_time


def parse_redundant(redundant_retrieve_info, redundant_generate_info,
                    runtime_info):
    run_times = []
    graph_query_times = []
    prefill_times = []
    generate_times = []
    decode_times = []
    retrieve_times = []
    redundant_retrieve_times = []
    redundant_generate_times = []

    print('redundant retrieve:', len(redundant_retrieve_info))
    print('redundant generate:', len(redundant_generate_info))
    print('runtime:', len(runtime_info))

    for item in runtime_info[:]:
        id = item.get('id', None)
        retrieve_time = item.get('retrieve', None)
        graph_query_time = item.get('graph_query', None)

        decode_time = item.get('decode_time', None)
        redundant_decode_time = item.get('redundant_decode_time', None)

        prefill_time = item.get('prefill_time', None)

        # actual_decode_time = item.get('actual_decode_time', None)
        # print(id, redundant_generate_info[id])
        if id not in redundant_generate_info or id not in redundant_retrieve_info:
            # print('shit1')
            continue

        if redundant_generate_info[id] < 0:
            print('shit2')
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

    args = parser.parse_args()
    if not args.db:
        args.db = args.dataset
    print(args)

    pruning = args.pruning

    # if args.dataset == 'rgb':
    #     questions, answers = get_rgb_questions_answer()
    # elif args.dataset == 'multihop':
    #     questions, _ = get_multihop_questions_answer()
    # elif args.dataset == 'squad':
    #     _, questions, _ = get_squad_info(name='train')
    #     questions = [q for qs in questions for q in qs]
    # elif args.dataset == 'musique':
    #     _, questions, _ = get_musique_info()
    # else:
    #     raise NotImplementedError

    all_entities = get_entities(
        f'/home/yuanh/rag-cache/data/triplets/{args.dataset}_triplets.json')

    # log_file = f'./log/{args.generate}_{pruning}_{args.dataset}.json'
    log_file = f'./log/{args.dataset}_ent{args.entnum}_limit{args.limit}_pruning{args.pruning}_{args.generate}.json'
    from utils.base import file_exist
    assert file_exist(log_file), log_file

    # Parse the log file
    redundant_retrieve_info1 = redundant_retrieve(all_entities, log_file)
    # print(redundant_retrieve_info)

    # redundant_retrieve_info2 = parse_redundant_retrieve(
    # args.db, all_entities, log_file)

    redundant_generate_info = redundant_generate(log_file)

    redundant_generate_by_locality_info = redundant_generate_locality(log_file)

    # print(len(redundant_retrieve_info1))
    # print(len(redundant_generate_info))
    # print(len(redundant_generate_info))

    runtime_info = get_runtime(log_file)
    # print(len(runtime_info))
    # exit(0)

    print("########## 按照实体占比计算查询冗余, 局部性导致的生成冗余")
    parse_redundant(redundant_retrieve_info1,
                    redundant_generate_by_locality_info, runtime_info)

    print("########## 按照实体占比计算查询冗余")
    parse_redundant(redundant_retrieve_info1, redundant_generate_info,
                    runtime_info)

    # print("\n########## 单独执行查询然后计算比例")
    # parse_redundant(redundant_retrieve_info2, redundant_generate_info,
    #                 runtime_info)
