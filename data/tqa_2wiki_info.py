# import argparse
import json
# import os
from utils import file_exist
# from llama_index.core import Document
from data.paths import RGB_DATAPATH, TQA_TRAIN_DATAPATH, TQA_TEST_DATAPATH  # noqa
from utils import read_json, save_to_json  # noqa
# import random


def process_instance(tqa_instances):
    questions, answers, documents = [], [], []
    for item in tqa_instances:
        questions.append(item['question'])
        answers.append(item['answers'])
        # documents.append([i['text'] for i in item['documents']][:2])
        documents.append([i['text'] for i in item['documents']])

    # print(f'load {len(questions)} questions.')
    # print(f'load {len(answers)} answers.')
    # print(f'load {len(documents)} documents.')

    all_docs = []
    for docs in documents:
        all_docs += docs

    # print("all_docs:", len(all_docs))
    # import numpy as np
    # print("avg_docs_length:", np.average([len(doc) for doc in all_docs]))
    # print("max_doc_length:", np.max([len(doc) for doc in all_docs]))
    # print("min_doc_length:", np.min([len(doc) for doc in all_docs]))
    return (questions, answers, documents)


def tqa_2wiki_trian_info():
    TQA_2WIKI_TRAIN_DATAPATH = "/home/hdd2/dataset/block-attn/cache/tqa_2wiki_p20k"
    data_file = TQA_2WIKI_TRAIN_DATAPATH
    assert file_exist(data_file)

    with open(data_file, "r", encoding="utf-8") as f:
        tqa_instances = [json.loads(i) for i in f]

    print(f"tqa train has {len(tqa_instances)} item")

    all_labels = []

    from utils import checkanswer
    from utils import get_accuracy

    all_docs = []
    for item in tqa_instances:
        # question = item['question']
        answers = item['answers']
        generated = item['generated']
        documents = item['documents']
        all_docs += [doc['text'] for doc in documents]

        if isinstance(answers[0], str):
            answers = [answers]
        label = checkanswer(generated, answers)
        all_labels.append(label)

    acc = get_accuracy(all_labels)
    print("accuracy:", acc)
    print("all_docs:", len(all_docs))
    import numpy as np
    print("avg_docs_length:", np.average([len(doc) for doc in all_docs]))
    print("max_doc_length:", np.max([len(doc) for doc in all_docs]))
    print("min_doc_length:", np.min([len(doc) for doc in all_docs]))


def get_tqa_2wiki_train_instances(num_samples: int = -1):
    TQA_2WIKI_TRAIN_DATAPATH = "/home/hdd2/dataset/block-attn/cache/tqa_2wiki_p20k"
    data_file = TQA_2WIKI_TRAIN_DATAPATH
    assert file_exist(data_file)

    with open(data_file, "r", encoding="utf-8") as f:
        tqa_instances = [json.loads(i) for i in f]

    print(f"load {len(tqa_instances)} item from tqa_2wiki train ")

    if num_samples != -1:
        tqa_instances = tqa_instances[:num_samples]

    return process_instance(tqa_instances)


if __name__ == '__main__':

    # tqa_2wiki_trian_info()

    questions, answers, documents = get_tqa_2wiki_train_instances(
        num_samples=1000)

    questions, answers, documents = get_tqa_2wiki_train_instances(
        num_samples=-1)
