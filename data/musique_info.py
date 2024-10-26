# import argparse
import json
import os
# from utils.base import file_exist
# from llama_index.core.utils import print_text
# import random
from typing import List, Dict
from data.paths import MUSIQUE_DATAPATH


def read_jsonl(file_path: str) -> List[Dict]:
    with open(file_path, "r") as file:
        instances = [json.loads(line.strip()) for line in file if line.strip()]
    return instances


def get_musique_info(name='train', version='ans', num=-1):
    print(name, version)
    data_file = os.path.join(MUSIQUE_DATAPATH,
                             f'musique_{version}_v1.0_{name}.jsonl')
    data_json = read_jsonl(data_file)

    if num < len(data_json) and num > 0:
        import random
        random.seed(2000)
        data_json = random.sample(data_json, num)

    questions = []
    contexts = []
    answers = []
    for data in data_json:
        # print(data.keys())
        # id = data['id']
        # question_decomposition = data['question_decomposition']
        # answerable = data['answerable']
        # print(data.keys())
        paragraphs = data['paragraphs']
        question = data['question']
        answer = data['answer']
        answer_aliases = data['answer_aliases']

        questions.append(question)
        answers.append([answer] + answer_aliases)
        assert len(questions) == len(answers)

        for para in paragraphs:
            contexts.append(para['paragraph_text'])

        # assert answerable

        # print(id)
        # print(question)
        # print(question_decomposition, type(question_decomposition))
        # print(answer, type(answer))
        # print(answer_aliases, type(answer_aliases))
        # print(answerable, type(answerable))
        # print(paragraphs, type(paragraphs))
        # print()

    print(
        f'musique-{name}-{version} data: {len(data_json)}, paragraphs: {len(contexts)}, questions: {len(questions)}, answers: {len(answers)}'
    )

    return contexts, questions, answers


def combine_strings_by_word_count(string_list, max_words=4096):
    combined_list = []
    current_combined_str = []
    current_word_count = 0

    for s in string_list:
        word_count = len(s.split())

        if current_word_count + word_count > max_words:
            combined_list.append(' '.join(current_combined_str))
            current_combined_str = []
            current_word_count = 0

        current_combined_str.append(s)
        current_word_count += word_count

    if current_combined_str:
        combined_list.append(' '.join(current_combined_str))

    return combined_list


def get_musique_docs(name='train', version='ans', words=2048):
    contexts, _, _ = get_musique_info(name=name, version=version)
    # return contexts
    compress_context = combine_strings_by_word_count(contexts, max_words=words)
    return compress_context


if __name__ == '__main__':

    contexts, questions, answers = get_musique_info(name='train',
                                                    version='ans')
    contexts, questions, answers = get_musique_info(name='dev', version='ans')
    # contexts, questions, answers = get_musique_info(name='test', version='ans')