import argparse
import json
import os

from llama_index.core import Document

from utils.base import file_exist


def get_summary_docs(data_file):
    assert file_exist(data_file), f"{data_file} not exist!"

    instances = []
    with open(data_file, "r") as f:
        instances = json.load(f)

    text_list = []
    # summary_list = []
    for instance in instances:
        if isinstance(instance["source"], list):
            text_list += instance["source"]
        else:
            text_list += [instance["source"]]
        # summary_list += instance['summary']

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(" ")) for x in text_list])
    print(
        f"text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}"
    )

    # build document for llamaindex
    docs = [Document(text=t) for t in text_list]
    return docs


def get_questions_answer(data_file):
    assert file_exist(data_file), f"{data_file} not exist!"

    instances = []
    with open(data_file, "r") as f:
        instances = json.load(f)

    questions = []
    answers = []
    for instance in instances:
        questions.append(instance["question"])
        answers.append(instance["summary"])

    print(f"questions {len(questions)}, answers {len(answers)}")
    return questions, answers


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default="arxiv",
        # help='evaluetion dataset',
        choices=["arxiv", "usgovreport"],
    )
    args = parser.parse_args()

    instances = []

    home_dir = os.path.expanduser("~")
    data_dir = os.path.join(home_dir, "rag-cache/data/summary_data")
    data_file = os.path.join(data_dir, f"{args.dataset}.json")

    get_summary_docs(data_file)
    get_questions_answer(data_file)
