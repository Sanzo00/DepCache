import json
import os
from typing import Dict, List

from llama_index.core.utils import print_text

from data.paths import MULTIHOP_DATAPATH
from utils.base import file_exist


def get_multihop_info(q_type=None) -> Dict:
    data_file = os.path.join(MULTIHOP_DATAPATH, "dataset/process.json")
    assert file_exist(data_file), f"{data_file} not exist!"

    # dict_keys(['query', 'answer', 'question_type', 'evidence_list', 'id'])
    # question_type {'inference_query', 'temporal_query', 'comparison_query', 'null_query'}
    questions = []
    answers = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if q_type and data["question_type"] != "inference_query":
                continue
            questions.append(data["query"])
            answers.append(data["answer"])

    corpus_file = os.path.join(MULTIHOP_DATAPATH, "dataset/corpus.json")
    assert file_exist(corpus_file), f"{corpus_file} not exist!"
    with open(corpus_file, "r") as file:
        load_data = json.load(file)
    texts = [data["body"] for data in load_data]

    data_info = {
        "texts": texts,
        "questions": questions,
        "answers": answers,
    }

    return data_info


# # Function to check if there is an intersection of words between two strings
# def has_intersection(a, b):
#     a_words = set(a.split())
#     b_words = set(b.split())
#     return len(a_words.intersection(b_words)) > 0


# def multihop_checkanswer(prediction, ground_truth, verbose=False):
#     prediction = prediction.lower()
#     if not isinstance(ground_truth, list):
#         ground_truth = [ground_truth]
#     labels = []
#     for instance in ground_truth:
#         print(instance)
#         instance = instance.lower()
#         labels.append(has_intersection(prediction, instance))
#     return labels


# def get_accuracy(labels, info=None):
#     tt = 0
#     for label in labels:
#         if 0 not in label and 1 in label:
#             tt += 1
#     acc = tt / len(labels)

#     if info:
#         print_text(f"{info} accuracy {acc}\n", color="green")

#     return acc

if __name__ == "__main__":

    multihop_info = get_multihop_info()
    print(
        f"questions {len(multihop_info['questions'])} ",
        f"answers {len(multihop_info['answers'])} ",
        f"texts {len(multihop_info['texts'])} ",
    )

    multihop_info = get_multihop_info("inference_query")
    print(
        f"questions {len(multihop_info['questions'])} ",
        f"answers {len(multihop_info['answers'])} ",
        f"texts {len(multihop_info['texts'])} ",
    )
