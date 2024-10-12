# import argparse
import json
import os
# from utils.base import file_exist
# from llama_index.core.utils import print_text
from data.paths import SQUAD_DATAPATH
import random


def get_squad_info(name='train', version='1.1', num=None):
    data_file = os.path.join(SQUAD_DATAPATH, f'{name}-v{version}.json')

    with open(data_file, 'r', encoding='utf-8') as file:
        data_json = json.load(file)

    data = data_json['data']
    version = data_json['version']
    print(f'article: {len(data)}, version: {version}')

    if num:
        print(f'sample {num} articles.')
        random.seed(2000)
        data = random.sample(data, num)

    context = []
    questions = []
    answers = []

    for article_ix, article in enumerate(data):
        # print('article', article.keys())
        # print(article['title'], len(article['paragraphs']))
        for para_ix, para in enumerate(article['paragraphs']):
            # print("%s-%d-para-%d" % ('train', article_ix, para_ix))
            qas = para['qas']
            para_questions = [qa['question'] for qa in qas]
            para_answers = [[answers['text'] for answers in qa['answers']]
                            for qa in qas]
            filter_answers = [list(set(answers)) for answers in para_answers]
            assert isinstance(para['context'], str)
            context += [para['context']]
            questions += [para_questions]
            answers += [filter_answers]

    print(
        f'article: {len(data)}, paragraphs: {len(context)}, questions: {sum([len(x) for x in questions])}, answers: {sum([len(x) for x in answers])}'
    )

    return context, questions, answers


if __name__ == '__main__':

    # article: 442, paragraphs: 18896, questions: 87599, answers: 87599
    context, questions, answers = get_squad_info(name='train')  # 1177

    # article: 48, paragraphs: 2067, questions: 10570, answers: 10570
    context, questions, answers = get_squad_info(name='dev')  # 1169

    context, questions, answers = get_squad_info(name='train', num=100)

    get_squad_info(name='train', version='2.0')
    get_squad_info(name='dev', version='2.0')

    print(type(context), type(questions))
    print(type(context[0]), type(questions[0]))
