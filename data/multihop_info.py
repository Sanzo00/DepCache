import argparse
import json
import os
from typing import List

from llama_index.core import Document
from llama_index.core.utils import print_text

from data.paths import MULTIHOP_DATAPATH
from utils.base import file_exist
from utils.generate_question import (
    generate_retrieve_with_similar_question,
    generate_similar_question,
    set_chatbot,
)


def get_multihop_docs(data_file) -> List[Document]:
    assert file_exist(data_file), f"{data_file} not exist!"
    with open(data_file, "r") as file:
        load_data = json.load(file)
    # dict_keys(['title', 'author', 'source', 'published_at', 'category', 'url', 'body'])
    text_list = [data["body"] for data in load_data]
    documents = [Document(text=t) for t in text_list]
    return documents


def get_multihop_questions_answer():
    data_file = os.path.join(MULTIHOP_DATAPATH, "dataset/process.json")
    print(data_file)
    questions = []
    answers = []
    # dict_keys(['query', 'answer', 'question_type', 'evidence_list', 'id'])
    # question_type {'inference_query', 'temporal_query', 'comparison_query', 'null_query'}
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            questions.append(data["query"])
            answers.append(data["answer"])
            # assert isinstance(data['answer'], str)
            # assert isinstance(data['query'], str)
    return questions, answers


def get_multihop_infer_questions_answer():
    data_file = os.path.join(MULTIHOP_DATAPATH, "dataset/process.json")
    print(data_file)
    questions = []
    answers = []
    # dict_keys(['query', 'answer', 'question_type', 'evidence_list', 'id'])
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data["question_type"] != "inference_query":
                continue
            questions.append(data["query"])
            answers.append(data["answer"])

            # assert isinstance(data['answer'], str)
            # assert isinstance(data['query'], str)
    return questions, answers


# Function to check if there is an intersection of words between two strings
def has_intersection(a, b):
    a_words = set(a.split())
    b_words = set(b.split())
    return len(a_words.intersection(b_words)) > 0


def multihop_checkanswer(prediction, ground_truth, verbose=False):
    prediction = prediction.lower()
    if not isinstance(ground_truth, list):
        ground_truth = [ground_truth]
    labels = []
    for instance in ground_truth:
        print(instance)
        instance = instance.lower()
        labels.append(has_intersection(prediction, instance))
    return labels


def get_accuracy(labels, info=None):
    tt = 0
    for label in labels:
        if 0 not in label and 1 in label:
            tt += 1
    acc = tt / len(labels)

    if info:
        print_text(f"{info} accuracy {acc}\n", color="green")

    return acc


# Function to calculate evaluation metrics
def calculate_metrics(pred_list, gold_list):
    tp = sum(
        1
        for pred, gold in zip(pred_list, gold_list)
        if has_intersection(pred.lower(), gold.lower())
    )
    fp = sum(
        1
        for pred, gold in zip(pred_list, gold_list)
        if not has_intersection(pred.lower(), gold.lower())
    )
    fn = len(gold_list) - tp

    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = (
        2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0
    )
    return precision, recall, f1


def generate_question(num=5):
    # generate similary question
    questions, _ = get_multihop_infer_questions_answer()
    output_path = "./multihop/dataset/corpus_sim.json"
    set_chatbot("deepseek")
    generate_similar_question(questions=questions, output_path=output_path, num=num)

    # generate similary retrieve dataset
    home_dir = os.path.expanduser("~")
    retrieve_input_path = (
        f"{home_dir}/rag-cache/depattn/cache/multihop_ent10_pruning30.json"
    )
    retrieve_output_path = (
        f"{home_dir}/rag-cache/depattn/cache/multihop_ent10_pruning30_similary.json"
    )
    generate_retrieve_with_similar_question(
        retrieve_input_path, retrieve_output_path, output_path
    )


if __name__ == "__main__":

    # generate_question(num=5)

    parser = argparse.ArgumentParser()

    args = parser.parse_args()

    instances = []

    home_dir = os.path.expanduser("~")
    data_file = os.path.join(home_dir, "rag-cache/data/multihop/dataset/corpus.json")

    get_multihop_docs(data_file)

    questions, answers = get_multihop_questions_answer()
    print(f"questions length:{len(questions)}")

    print(f"questions: {len(questions)}")
    print(questions[:1])

    print(f"answers: {len(answers)}")
    print(answers[:3])

    questions, answers = get_multihop_infer_questions_answer()
    print(f"questions length:{len(questions)}")
