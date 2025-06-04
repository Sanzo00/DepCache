# import argparse
import json
import os
from collections import Counter

# from llama_index.core import Document
from data.paths import DRAGONBALL_DATAPATH
from utils import file_exist, read_jsonl, save_to_json


def get_dragonball_info(language=None, query_type=None):
    data_path = os.path.join(DRAGONBALL_DATAPATH, "dragonball_queries.jsonl")
    assert file_exist(data_path), f"{data_path} not exist!"

    questions = []
    answers = []
    question_types = []
    languages = []
    domains = []
    question_types = []
    # contexts = []

    data = read_jsonl(data_path)

    #  with open(data_path, "r", encoding="utf-8") as f:
    #     for line in f:
    #         data = json.loads(line)

    for ins in data:
        # contexts.append(ins["context"])

        domain = ins["domain"]
        language = ins["language"]
        query_type = ins["query"]["query_type"]

        # query_type_st.add(query["query_type"])
        # if query["query_type"] not in ["Factual Question"]:
        #     continue
        # ground_truth = ins["ground_truth"]
        if language is not None and language != ins["language"]:
            continue

        if query_type is not None and query_type != ins["language"]:
            continue

        question = ins["query"]["content"]
        answer = ins["ground_truth"]["content"]

        assert isinstance(question, str)
        assert isinstance(answer, str)

        questions.append(question)
        answers.append(answer)
        languages.append(language)
        domains.append(domain)
        question_types.append(query_type)

    data_info = {
        # "contexts": contexts,
        "questions": questions,
        "answers": answers,
        "languages": languages,
        "domains": domains,
        "question_types": question_types,
    }

    return data_info


if __name__ == "__main__":

    data_info = get_dragonball_info()
    print(f"questions: {len(data_info['questions'])}")
    print(f"answers: {len(data_info['answers'])}")

    num_en_questions = sum(1 for lang in data_info["languages"] if lang == "en")
    print(f"Number of questions with language='en': {num_en_questions}")

    question_type_counts = Counter(data_info["question_types"])

    print(f"Total number of question types: {len(question_type_counts)}")

    for qtype, count in question_type_counts.items():
        print(f"{qtype}: {count} questions")

    # print(f"contexts: {len(data_info['contexts'])}")
