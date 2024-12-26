# import argparse
import json
import os
from utils import file_exist
# from llama_index.core import Document
from data.paths import RGB_DATAPATH, TQA_TRAIN_DATAPATH, TQA_TEST_DATAPATH
from utils import read_json, save_to_json  # noqa
import random
# import numpy as np
# from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedModel, AutoModel
# import torch

# model_name = "facebook/contriever-msmarco"
# retrieval_tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
#     pretrained_model_name_or_path=model_name)
# model: PreTrainedModel = AutoModel.from_pretrained(
#     pretrained_model_name_or_path=model_name,
#     torch_dtype=torch.bfloat16,
#     device_map="cuda:0")

# SFTDataInstance(prompt="",
#                         question=ins['question'],
#                         answers=ins['answers'],
#                         generated='',
#                         inputs=SFTDataInstanceInputs(input_ids=[],
#                                                         labels=[]),
#                         documents=documents[:10])


def process_instance(tqa_instances):
    # data_log = {}
    # if file_exist(data_log_file):
    #     data_log = read_json(data_log_file)
    questions, answers, documents = [], [], []
    for item in tqa_instances:
        questions.append(item['question'])
        answers.append(item['answers'])
        # documents.append([i['text'] for i in item['documents']][:2])
        documents.append([i['text'] for i in item['documents']][:])

    print(f'load {len(questions)} questions.')
    print(f'load {len(answers)} answers.')
    print(f'load {len(documents)} documents.')
    
    all_docs = sum([len(x) for x in documents])
    print([len(x) for x in documents])
    print(len([len(x) for x in documents]))
    print(all_docs)



    # print(f'load {len(ids)} ids.')
    # document_length = [len(doc) for doc in documents]
    # print(f'documents min/max/avg length: {np.min(document_length)}/{np.max(document_length)}/{np.average(document_length)}')

    return (questions, answers, documents)


def get_tqa_train_instances(num_samples: int = -1):
    data_file = TQA_TRAIN_DATAPATH
    assert file_exist(data_file)
    # data_log_file= '/home/yuanh/rag-cache/data/tqa_train_query_docs.json'


    # print(data_file)
    # exit(9)

    with open(data_file, "r", encoding="utf-8") as f:
        tqa_instances = [json.loads(i) for i in f]

    print(f"tqa train has {len(tqa_instances)} item")

    random.seed(2000)
    if num_samples != -1:
        print(f"sample {num_samples} samples.")
        tqa_instances = random.sample(population=tqa_instances, k=num_samples)

    return process_instance(tqa_instances)


def get_tqa_test_instances(num_samples: int = -1):
    data_file = TQA_TEST_DATAPATH
    assert file_exist(data_file)

    with open(data_file, "r", encoding="utf-8") as f:
        tqa_instances = [json.loads(i) for i in f]

    print(f"tqa test has {len(tqa_instances)} item")

    random.seed(2000)
    if num_samples != -1:
        print(f"sample {num_samples} samples.")
        tqa_instances = random.sample(population=tqa_instances, k=num_samples)

    return process_instance(tqa_instances)


def get_rgb_docs_str(name='en'):
    data_file = os.path.join(RGB_DATAPATH, f"{name}.json")
    assert file_exist(data_file), f"{data_file} not exist!"
    instances = []
    with open(data_file, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    text_list = []
    for instance in instances:
        # text_list += instance['positive']
        # text_list += instance['negative']
        text_list += concat_strings_in_list(instance['positive'])
        text_list += concat_strings_in_list(instance['negative'])

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(' ')) for x in text_list])
    print(
        f'{name} text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}'
    )

    return text_list


def concat_strings_in_list(input_list):
    if not isinstance(input_list, list):
        raise ValueError("The input must be a list.")

    if all(isinstance(item, str) for item in input_list):
        return input_list
    elif all(isinstance(item, list) for item in input_list):
        result = [' '.join(sublist) for sublist in input_list]
        return result
    else:
        raise ValueError(
            "The items in the list must either all be strings or all be lists."
        )


def get_rgb_questions_answer():
    rgb_data_path = os.path.join(RGB_DATAPATH, "en.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"

    # read rgb data
    questions = []
    answers = []
    with open(rgb_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            # print(json.loads(line).keys())
            questions.append(json.loads(line)['query'])
            answers.append(json.loads(line)['answer'])
    return questions, answers


def get_rgb_info(*args, data_file='/home/hdd/dataset/kg-data/rgb/en.json'):
    print(data_file)
    assert file_exist(data_file), f"{data_file} not exist!"
    results = {arg: [] for arg in args}

    with open(data_file, 'r') as f:
        for line in f:
            line_data = json.loads(line)
            for arg in args:
                results[arg].append(line_data.get(arg, None))

    return [results[arg] for arg in args]


if __name__ == '__main__':

    # questions, answers, documents, ids = get_tqa_train_instances()
    # tqa train has 78785 item
    # load 78785 questions.
    # load 78785 answers.
    # load 7878500 documents.
    # load 7878500 ids.
    # documents min/max/avg length: 201/2510/609.6103345814558

    questions, answers, documents = get_tqa_train_instances(
        num_samples=1000)

    # questions, answers, documents, ids = get_tqa_test_instances()
    # tqa test has 11313 item
    # load 11313 questions.
    # load 11313 answers.
    # load 1131300 documents.
    # load 1131300 ids.
    # documents min/max/avg length: 297/1615/609.9208468134005
