import argparse
import json
import os
from utils.base import file_exist
from llama_index.core import Document


def get_rgb_docs(data_file):
    instances = []
    with open(data_file, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    text_list = []
    for instance in instances:
        text_list += instance['positive']
        text_list += instance['negative']

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(' ')) for x in text_list])
    print(
        f'text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}'
    )

    # build document for llamaindex
    rgb_docs = [Document(text=t) for t in text_list]
    return rgb_docs


def get_rgb_questions_answer():
    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "./rag-cache/data/rgb/en.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"

    # read rgb data
    questions = []
    answers = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            questions.append(json.loads(line)['query'])
            answers.append(json.loads(line)['answer'])
    return questions, answers


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dataset',
        type=str,
        default='en',
        help='evaluetion dataset',
        choices=['en', 'zh', 'en_int', 'zh_int', 'en_fact', 'zh_fact'])
    args = parser.parse_args()

    instances = []

    home_dir = os.path.expanduser('~')
    data_dir = os.path.join(home_dir, 'rag-cache/data/rgb')
    data_file = os.path.join(data_dir, f'{args.dataset}.json')

    with open(data_file, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    for instance in instances:
        # print(instance.keys())
        id = instance['id']
        query = instance['query']
        answer = instance['answer']
        positive = instance['positive']
        negative = instance['negative']
        print(id, query)
        print(f'positive {len(positive)} {[len(x) for x in positive]}')
        print(f'negative {len(negative)} {[len(x) for x in negative]}')
        print()
    print()

    positive_docs = [
        doc for instance in instances for doc in instance['positive']
    ]
    negative_docs = [
        doc for instance in instances for doc in instance['negative']
    ]
    all_docs = positive_docs + negative_docs
    print(
        f'positive_num: {len(positive_docs)}, negative_num: {len(negative_docs)}, all_doc_num: {len(all_docs)}'
    )

    alpha_count = [len(doc) for doc in all_docs]
    word_count = [len(doc.split(' ')) for doc in all_docs]
    print(f'alpha: {sum(alpha_count)}, word: {sum(word_count)}')
