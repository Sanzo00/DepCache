import json
import re

from calcualte_similarity import calculate_similarity
from utils import file_exist, read_json, save_to_json
from utils.llm_env import ChatBot

chatbot = ChatBot("deepseek")


def set_chatbot(llm_supplier):
    global chatbot
    if chatbot.llm_supplier != llm_supplier:
        chatbot = ChatBot(llm_supplier)


def extract_json_str(text: str) -> str:
    match = re.search(r"\{.*\}", text.strip(), re.MULTILINE | re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError(f"Could not extract json string from output: {text}")
    return match.group()


# # 从语义相似度和提取三元组相似度上来检查similar_question是否符合标准
# def check_similarity(llm_env, similar_question, query_entities):
#     label = False
#     similarity_score = calculate_similarity(similar_question, query)
#     entities = llm_env.get_entities(similar_question)
#     entities_set = set(entities)
#     query_entities_set = set(query_entities)
#     common_elements = entities_set & query_entities_set
#     common_elements_count = len(common_elements)
#     query_entities_length = len(query_entities)
#     rito = common_elements_count / query_entities_length
#     print(f"similarity_score:{similarity_score },rito:{rito}")

#     if similarity_score >= 0.75 and rito >= 0.5:
#         label = True
#     elif rito >= 0.70:
#         label = True
#     return label


# # remain_num 代表还需要几个相似的问题， n代表递归的深度
# def check_and_regenerate(llm_env, response_list: list, query, remain_num=3, n=0):
#     # 强制递归深度不能大于10，防止一直调用大模型
#     if n > 5:
#         return []

#     query_entities = llm_env.get_entities(query)
#     similar_list = []
#     correct_num = 0
#     for question in response_list:
#         label = check_similarity(llm_env, question, query_entities)
#         if label:
#             correct_num = correct_num + 1
#             similar_list.append(question)

#     if correct_num >= remain_num:
#         similar_list = similar_list[:remain_num]
#         return similar_list
#     else:
#         diff = remain_num - correct_num
#         formatted_template = template.format(query=query, num="five")
#         response = generate_question(llm_env.llm, formatted_template)
#         response_list2 = parse_response(response)

#         return similar_list + check_and_regenerate(
#             llm_env, response_list2, query, diff, n=n + 1
#         )


# def get_test_question_list(question_data_dir):
#     question_list = []
#     with open(question_data_dir, "r") as f:
#         for line in f:
#             question_list.append(json.loads(line))
#     return question_list


# def get_last_processed_id(file_path):
#     try:
#         question_list = []
#         with open(file_path, "r") as f:
#             for line in f:
#                 question_list.append(json.loads(line))
#         print(question_list)
#         return int(question_list[-1]["id"])

#     except FileNotFoundError:
#         return None


generate_similar_question_prompt = """
### Instruction
You are an advanced AI language model specialized in generating semantically similar questions. Given an input question, your task is to generate up to {num} similar questions while maintaining the core meaning but varying the phrasing.

Your final response should be formatted as follows:

**Output:**
```json
{{
    "similar_questions": [
        "Generated similar question 1",
        "Generated similar question 2",
        ...
    ]
}}

### Example

Input: “What is the capital of France?”

Output:
{{
    "similar_questions": [
        "Which city serves as the capital of France?",
        "What city is recognized as the capital of France?"
    ]
}}


### Task
Your task is to generate {num} similar questions based on the input question.

Input: "{query}"

Output:
"""


def similar_question(question, num=5):
    prompt = generate_similar_question_prompt.format(query=question, num=num)
    for attempt in range(3):
        try:
            response = chatbot.chat(context=prompt)

            output = extract_json_str(response)

            parsed_output = json.loads(output)
            assert "similar_questions" in parsed_output

            return parsed_output["similar_questions"]

        except (ValueError, json.JSONDecodeError) as e:
            print(f"Attempt {attempt + 1} failed: {e}")
    return []


def generate_similar_question(questions, output_path, num=5):

    data = {}
    if file_exist(output_path):
        data = read_json(output_path)

    for question in questions:
        if question not in data:
            data[question] = []
        last_num = num - len(data[question])
        if last_num <= 0:
            continue
        similar_questions = similar_question(question, max(3, last_num))
        data[question] = list(set(data[question]) | set(similar_questions))
        save_to_json(output_path, data)


def generate_question_from_text(question, text, output_path, num=5):

    pass


if __name__ == "__main__":

    questions = [
        "What is a Graph Neural Network (GNN), and how is it applied in recommendation systems?",
        "What are the main differences between GraphRAG and VectorRAG in a Retrieval-Augmented Generation (RAG) system?",
        "What is the role of KV Cache in LLM inference?",
        "How can artificial intelligence improve the accuracy of hot metal quality assessment in manufacturing?",
        "What factors influence a website’s search engine ranking in SEO?",
    ]

    generate_similar_question(questions=questions, output_path="./test.log", num=5)
