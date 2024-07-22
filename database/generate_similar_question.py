# import logging
import os
# import sys
# from llama_index_client import OpenAiEmbedding
# from llama_index.core import PromptTemplate

# from llama_index.llms.openai import OpenAI
import json
from utils.llm_env import OllamaEnv
from calcualte_similarity import calculate_similarity

# from llama_index.core import download_loader

template = (
    "You are an assistant in generating similar text. \n"
    "From the given question \"{query}\", generate {num} related questions that a user might also ask on the same topic.\n"
    "Format each question as follows:\n"
    "Q1: [First related question]\n"
    "Q2: [Second related question]\n"
    "Q3: [Third related question]\n"
    "Q4: [Fourth related question]\n"
    "Q5: [Fifth related question]\n")

query = "What is the capital of France?"
formatted_template = template.format(query=query, num="five")
# print(formatted_template)


def generate_question(llm, prompt=formatted_template):
    response = llm.complete(prompt)
    print(f"response.text:{response.text}")
    return response.text


def parse_response(response: str):
    lines = response.split('\n')

    similar_questions = []

    for line in lines:
        if line.strip().startswith('Q'):
            # Find the position of the colon
            colon_pos = line.find(':')
            question = line[colon_pos + 1:].strip()
            similar_questions.append(question)

    return similar_questions


# entities = self.llm_env.get_entities(question)


#从语义相似度和提取三元组相似度上来检查similar_question是否符合标准
def check_similarity(llm_env, similar_question, query_entities):
    label = False
    similarity_score = calculate_similarity(similar_question, query)
    entities = llm_env.get_entities(similar_question)
    entities_set = set(entities)
    query_entities_set = set(query_entities)
    common_elements = entities_set & query_entities_set
    common_elements_count = len(common_elements)
    query_entities_length = len(query_entities)
    rito = common_elements_count / query_entities_length
    print(f"similarity_score:{similarity_score },rito:{rito}")

    if similarity_score >= 0.75 and rito >= 0.5:
        label = True
    elif rito >= 0.70:
        label = True
    return label


# remain_num 代表还需要几个相似的问题， n代表递归的深度
def check_and_regenerate(llm_env,
                         response_list: list,
                         query,
                         remain_num=3,
                         n=0):
    #强制递归深度不能大于10，防止一直调用大模型
    if n > 5:
        return []

    query_entities = llm_env.get_entities(query)
    similar_list = []
    correct_num = 0
    for question in response_list:
        label = check_similarity(llm_env, question, query_entities)
        if label:
            correct_num = correct_num + 1
            similar_list.append(question)

    if correct_num >= remain_num:
        similar_list = similar_list[:remain_num]
        return similar_list
    else:
        diff = remain_num - correct_num
        formatted_template = template.format(query=query, num="five")
        response = generate_question(llm_env.llm, formatted_template)
        response_list2 = parse_response(response)

        return similar_list + check_and_regenerate(
            llm_env, response_list2, query, diff, n=n + 1)


def get_test_question_list(question_data_dir):
    question_list = []
    with open(question_data_dir, 'r') as f:
        for line in f:
            question_list.append(json.loads(line))
    return question_list


def get_last_processed_id(file_path):
    try:
        question_list = []
        with open(file_path, 'r') as f:
            for line in f:
                question_list.append(json.loads(line))
        print(question_list)
        return int(question_list[-1]["id"])

    except FileNotFoundError:
        return None


def process_rgb(rgb_path, llm_env, output_json_path):
    question_list = get_test_question_list(rgb_path)
    with open(output_json_path, 'a') as json_file:
        last_processed_id = get_last_processed_id(output_json_path)
        print(last_processed_id)
        if last_processed_id is not None:
            for question in question_list[last_processed_id + 1:]:
                id = question['id']
                query = question['query']
                template = (
                    "You are an assistant in generating similar text. \n"
                    "From the given question \"{query}\", generate {num} related questions that a user might also ask on the same topic.\n"
                    "Format each question as follows:\n"
                    "Q1: [First related question]\n"
                    "Q2: [Second related question]\n"
                    "Q3: [Third related question]\n"
                    "Q4: [Fourth related question]\n"
                    "Q5: [Fifth related question]\n")
                formatted_template = template.format(query=query, num="five")
                response = generate_question(llm, formatted_template)
                response_list = parse_response(response)
                similar_list = check_and_regenerate(llm_env, response_list,
                                                    query)
                result = {
                    "id": id,
                    "query": query,
                    "similar_list": similar_list
                }
                json_file.write(json.dumps(result) + '\n')

        else:
            for question in question_list:
                id = question['id']
                query = question['query']
                template = (
                    "You are an assistant in generating similar text. \n"
                    "From the given question \"{query}\", generate {num} related questions that a user might also ask on the same topic.\n"
                    "Format each question as follows:\n"
                    "Q1: [First related question]\n"
                    "Q2: [Second related question]\n"
                    "Q3: [Third related question]\n"
                    "Q4: [Fourth related question]\n"
                    "Q5: [Fifth related question]\n")
                formatted_template = template.format(query=query, num="five")
                response = generate_question(llm, formatted_template)
                response_list = parse_response(response)
                similar_list = check_and_regenerate(llm_env, response_list,
                                                    query)
                result = {
                    "id": id,
                    "query": query,
                    "similar_list": similar_list
                }
                json_file.write(json.dumps(result) + '\n')


if __name__ == '__main__':
    home_dir = os.path.expanduser("~")
    # stor_retry_question_path = os.path.join(home_dir,
    #                                     'NeutronRAG/result/hybridrag_response/retry/arxiv.json')
    rgb_path = os.path.join(
        home_dir, "Rag_cache_summary_branch/rag-cache/data/rgb/en.json")
    llm_env = OllamaEnv(llm_mode_name="llama2:70b", port=11434)
    llm = llm_env.llm
    process_rgb(rgb_path, llm_env, "results.json")
    out_put_path = "/home/lipz/Rag_cache_summary_branch/rag-cache/database/results.json"

    # t = get_last_processed_id(out_put_path)
    # print("t:",t)
    # question_list = get_test_question_list(rgb_path)
    # for item in question_list:
    #     print(item["id"])
    # response = generate_question(llm)
    # response_list = parse_response(response)

    # similar_list = check_and_regenerate(llm_env,response_list,query)

    # print(f"similar_list:{similar_list}")
