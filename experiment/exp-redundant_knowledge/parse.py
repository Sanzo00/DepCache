import json
import re
import numpy as np
from transformers import AutoTokenizer
from utils.base import parse_str
from database.nebulagraph import NebulaDB


def encode(text, tokenizer: AutoTokenizer, add_special_tokens=True):
    # Encode the text using the tokenizer, with optional special tokens
    return tokenizer.encode(text, add_special_tokens=add_special_tokens)


def parse_contextual_info(response):
    # Search for the contextual information section in the response
    match = re.search(r'Contextual information used:\n([\s\S]*?)(?:\n{2,}|\Z)',
                      response, re.IGNORECASE)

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
    with open(file_path, 'r') as file:
        data = json.load(file)

    results = {}
    used_information_rate = []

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

        # Calculate information rate if nodes_text exists
        n_informations = len(nodes_text[0].split(','))
        used_information_rate.append(len(contextual_info) / n_informations)

        # Append the processed result to the results list
        results[id] = 1 - len(contextual_info) / n_informations
        # results.update({
        #     'id': {
        #     'response': response,
        #     'generate': generate_len,
        #     'contextual_info': contextual_info,
        #     'redundant_rate': 1 - len(contextual_info) / n_informations
        #     }
        # })

    correct_question_rate = len(results) / len(data)
    redundant_ratio = 1 - np.mean(used_information_rate)
    print(
        f"Correct question: {len(results)}/{len(data)} = {correct_question_rate:.4f}"
    )
    print(
        f"Redundant ratio of {len(results)} questions: {redundant_ratio:.4f}")

    return results


def get_runtime(file_path):

    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    llama_tokenizer = AutoTokenizer.from_pretrained(
        '/home/hdd/model/LLama-2-13b-hf')

    correct_num = 0
    skip_num = 0
    results = []
    for item in data:

        if 'label' not in item or 0 in item['label']:
            continue

        correct_num += 1

        # label = item.get('label', None)
        graph_query = item.get('graph_query', None)
        retrieve = item.get('retrieve', None)
        # prompt_len = item.get('prompt_len', None)

        response: str = item.get('response', None)
        # generate = item.get('generate', None)
        # generate_time = item.get('generate_time', None)
        prefill_time = item.get('prefill_time', None)
        decode_time = item.get('decode_time', None)
        id = item.get('id', None)

        if 'contextual information used' not in response.lower():
            skip_num += 1
            continue

        explain_pos = response.lower().find('contextual information used')
        explain_stences = response[explain_pos:]

        generate_token = encode(response,
                                llama_tokenizer,
                                add_special_tokens=False)

        explain_token = encode(explain_stences,
                               llama_tokenizer,
                               add_special_tokens=False)

        generate_token_len = len(generate_token)
        explain_token_len = len(explain_token)

        actual_decode_rate = (1 - explain_token_len / generate_token_len)
        actual_decode_time = decode_time * actual_decode_rate
        actual_generate_time = prefill_time + actual_decode_time

        results.append({
            'id': id,
            'retrieve': retrieve,
            'graph_query': graph_query,
            'generate_time': actual_generate_time,
            'prefill_time': prefill_time,
            'actual_decode_time': actual_decode_time,
        })

    # # 格式化输出
    # formatted_results = json.dumps(results, indent=4)
    # print(formatted_results)

    return results


def redundant_retrieve(entities, file_path):
    id_keywords = {}

    # parse the keywords of each question
    keyword_str = parse_str(file_path, start='subjs: [', end=']')

    # filter unused kyewords
    for id, keyword in enumerate(keyword_str):
        keyword_list = keyword.split(', ')
        keyword_list = [keyword.strip("'") for keyword in keyword_list]
        id_keywords[id] = set(keyword_list) & entities

    # compute redundant keywords rate of each question
    id_redundant_retrieve = {}
    retrieved_keyword = set()
    for id, keyword in id_keywords.items():
        redundant_retrieve = retrieved_keyword & keyword
        id_redundant_retrieve[id] = len(redundant_retrieve) / len(keyword)
        retrieved_keyword.update(keyword)
        # print(id_redundant_retrieve[id], redundant_retrieve)

    return id_redundant_retrieve


# file_paths = [
#     'llama2:70b/llama2:70b_20_rgb-2024-09-16_01-34-38.log',
#     'llama2:70b/llama2:70b_30_rgb-2024-09-14_00-35-06.log',
#     'llama2:70b/llama2:70b_40_rgb-2024-09-16_02-49-04.log',
#     'llama2:70b/llama2:70b_50_rgb-2024-09-16_04-14-52.log',
#     'llama2:70b/llama2:70b_60_rgb-2024-09-16_05-49-47.log',
#     'llama3:70b/llama3:70b_20_rgb-2024-09-14_22-01-17.log',
#     'llama3:70b/llama3:70b_30_rgb-2024-09-14_15-54-41.log',
#     'llama3:70b/llama3:70b_40_rgb-2024-09-14_22-55-51.log',
#     'llama3:70b/llama3:70b_50_rgb-2024-09-15_00-20-47.log',
#     'llama2:70b/llama2:70b_60_rgb-2024-09-16_05-49-47.log',
# ]

# for file_path in file_paths:
#     print(file_path)
#     processed_data = redundant_generate(file_path)
#     print()

# print(json.dumps(processed_data, indent=2, ensure_ascii=False))

graph_db = NebulaDB('rgb')
entities = graph_db.entities
file_path = 'llama2:70b_30.log'
redundant_retrieve_info = redundant_retrieve(entities, file_path)

file_path = 'llama2:70b_30_rgb-2024-09-16_09-01-50.log'
redundant_generate_info = redundant_generate(file_path)
runtime_info = get_runtime(file_path)

run_times = []
redundant_retrieve_times = []
redundant_generate_times = []

for item in runtime_info:
    id = item.get('id', None)
    retrieve_time = item.get('retrieve', None)
    graph_query_time = item.get('graph_query', None)
    generate_time = item.get('generate_time', None)
    prefill_time = item.get('prefill_time', None)

    # actual_decode_time = item.get('actual_decode_time', None)

    # print(id, redundant_generate_info[id])
    assert id in redundant_generate_info, id
    assert id in redundant_retrieve_info, id

    redundant_prefill_time = prefill_time * redundant_generate_info[id]
    redundant_graph_query = graph_query_time * redundant_retrieve_info[id]

    one_query_time = generate_time + retrieve_time

    run_times.append(one_query_time)
    redundant_retrieve_times.append(redundant_graph_query)
    redundant_generate_times.append(redundant_prefill_time)

avg_runtime = np.average(run_times)
avg_redundant_retrieve = np.average(redundant_retrieve_times)
avg_redundant_generate = np.average(redundant_generate_times)
print(f"avg_runtime: {avg_runtime:.3f}")
print(
    f"avg_redundant_retrieve: {avg_redundant_retrieve:.3f}, avg_redundant_generate: {avg_redundant_generate:.3f}"
)
