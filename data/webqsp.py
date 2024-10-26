import numpy as np
from tqdm import tqdm
from datasets import load_dataset, concatenate_datasets
from typing import Tuple, List

from data.paths import WEBQSP_DATAPATH
from utils.base import save_to_jsonl, read_jsonl, escape_str
from utils.base import save_to_json

import random
from utils.base import file_exist


def dataset_indices():
    dataset = load_dataset("rmanluo/RoG-webqsp")

    train_indices = np.arange(len(dataset['train']))
    val_indices = np.arange(len(dataset['validation'])) + len(dataset['train'])
    test_indices = np.arange(len(dataset['test'])) + len(
        dataset['train']) + len(dataset['validation'])
    return train_indices, val_indices, test_indices


def generate_data_json():
    print("####### generate_data_json")

    def process_data(dataset):
        all_data = []
        for i, data in tqdm(enumerate(dataset),
                            'process dataset',
                            total=len(dataset)):
            graph = data['graph']

            triplets = []
            for h, r, t in graph:
                r = r.split('.')[-1]
                h = escape_str(h)
                r = escape_str(r)
                t = escape_str(t)
                triplets.append(
                    (h.capitalize(), r.capitalize(), t.capitalize()))

            # print(len(triplets))
            # print(triplets[:3])
            graph = data['graph']
            question = data['question']
            answer = data['answer']
            q_entity = data['q_entity']
            a_entity = data['a_entity']
            choices = data['choices']

            data_item = {
                'id': i,
                'question': question,
                'answer': answer,
                'q_entity': q_entity,
                'a_entity': a_entity,
                'choices': choices,
                'triplets': triplets
            }
            all_data.append(data_item)
        return all_data

    dataset = load_dataset("rmanluo/RoG-webqsp")

    for name in ['train', 'validation', 'test']:
        file_path = f'{WEBQSP_DATAPATH}/{name}.jsonl'
        if file_exist(file_path):
            print(f"{file_path} exist.")
        else:
            n_dataset = dataset[name]
            n_data = process_data(n_dataset)
            save_to_jsonl(file_path, n_data)

    file_path = f'{WEBQSP_DATAPATH}/all.jsonl'
    if not file_exist(file_path):
        all_dataset = concatenate_datasets(
            [dataset['train'], dataset['validation'], dataset['test']])
        all_data = process_data(all_dataset)
        save_to_jsonl(file_path, all_data)
    else:
        print(f"{file_path} exist.")


def webqsp_info(name='train'):
    file_path = f'{WEBQSP_DATAPATH}/{name}.jsonl'
    data = read_jsonl(file_path)

    triplets = []
    for item in data:
        triplets += item['triplets']
    triplets = [tuple(x) for x in triplets]
    unique_triplets = set(triplets)

    l_ents = [h for h, _, _ in unique_triplets]
    t_ents = [t for _, _, t in unique_triplets]
    ents = set(l_ents + t_ents)

    print(f"######## {name} has {len(data)} graph")
    print(
        f"entities {len(ents)}, triplets {len(triplets)}, unique_triplets {len(unique_triplets)}"
    )

    print()


def webqsp_triplets(name='train'):
    file_path = f'{WEBQSP_DATAPATH}/{name}.jsonl'
    if file_exist(file_path):
        print(f"{file_path} exist.")
    else:
        data = read_jsonl(file_path)

        triplets = []
        for item in data:
            triplets += item['triplets']
        triplets = [tuple(x) for x in triplets]
        unique_triplets = list(set(triplets))
        save_to_json(f'{WEBQSP_DATAPATH}/{name}_triplets.json',
                     unique_triplets)


def get_webqsp_questions_answers(name='train',
                                 sample=None) -> Tuple[List[str], List[str]]:
    file_path = f'{WEBQSP_DATAPATH}/{name}.jsonl'

    data = read_jsonl(file_path)

    if sample and sample < len(data):
        random.seed(2000)
        data = random.sample(data, sample)

    questions = [item['question'] for item in data]
    answers = [item['answer'] for item in data]
    return questions, answers


if __name__ == '__main__':
    # generate_data_json()
    # webqsp_info('train')
    # webqsp_info('validation')
    # webqsp_info('test')

    # webqsp_triplets('validation')

    questions, answers = get_webqsp_questions_answers(name='validation')

    print(f"Total number of QA pairs: {len(questions)}")
    print("Example QA pairs:")
    for i in range(3):
        print(f"\nQuestion {i+1}: {questions[i]}")
        print(f"Answer {i+1}: {answers[i]}")

    file_path = f'{WEBQSP_DATAPATH}/validation.jsonl'
    data = read_jsonl(file_path)

    for item in data[0:3]:
        print('question', item['question'])
        print('answer', item['answer'])
        print('choices', item['choices'])
        print('q_entity', item['q_entity'])
        print('a_entity', item['a_entity'])
        print('triplets', item['triplets'][:3])
        print()
