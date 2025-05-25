# import argparse
import json
import os

# from llama_index.core import Document
from data.paths import DRAGONBALL_DATAPATH
from utils import file_exist, read_json, save_to_json


def get_dragonball_info():
    data_path = os.path.join(DRAGONBALL_DATAPATH, "dragonball.json")
    assert file_exist(data_path), f"{data_path} not exist!"

    questions = []
    answers = []
    contexts = []

    data = read_json(data_path)

    for ins in data:
        questions.append(ins["question"])
        answers.append(ins["answer"])
        contexts.append(ins["context"])

    data_info = {
        "contexts": contexts,
        "questions": questions,
        "answers": answers,
    }

    return data_info


# def get_dragonball_info():
#     data_path = os.path.join(DRAGONBALL_DATAPATH, "dragonball_queries.jsonl")
#     assert file_exist(data_path), f"{data_path} not exist!"

#     questions = []
#     answers = []

#     query_type_st = set()
#     # query_type: {'Factual Question', 'Multi-document Information Integration Question', 'Multi-document Comparison Question', 'Summarization Question', 'Irrelevant Unsolvable Question', 'Multi-document Time Sequence Question', 'Summary Question', 'Multi-hop Reasoning Question'}
#     with open(data_path, "r", encoding="utf-8") as f:
#         for line in f:
#             data = json.loads(line)
#             domain = data["domain"]  # noqa F841
#             language = data["language"]
#             if language == "zh":
#                 continue
#             query = data["query"]
#             query_type_st.add(query["query_type"])
#             if query["query_type"] not in ["Factual Question"]:
#                 continue
#             ground_truth = data["ground_truth"]
#             question = query["content"]
#             answer = ground_truth["content"]
#             assert isinstance(question, str)
#             assert isinstance(answer, str)

#             questions.append(question)
#             answers.append(answer)
# print(f'query_type:', query_type_st)
# return questions, answers


# data_info = {
#         "texts": texts,
#         "questions": questions,
#         "answers": answers,
#     }

# return data_info


if __name__ == "__main__":

    dragaonball_info = get_dragonball_info()
    print(f"questions: {len(dragaonball_info['questions'])}")
    print(f"answers: {len(dragaonball_info['answers'])}")
    print(f"contexts: {len(dragaonball_info['contexts'])}")
