# import argparse
import json
import os

# from llama_index.core import Document
from data.paths import DRAGONBALL_DATAPATH
from utils import file_exist, read_json, save_to_json


def get_dragonball_questions_answer():
    data_path = os.path.join(DRAGONBALL_DATAPATH, "dragonball_queries.jsonl")
    assert file_exist(data_path), f"{data_path} not exist!"

    print(data_path)

    questions = []
    answers = []

    query_type_st = set()
    # query_type: {'Factual Question', 'Multi-document Information Integration Question', 'Multi-document Comparison Question', 'Summarization Question', 'Irrelevant Unsolvable Question', 'Multi-document Time Sequence Question', 'Summary Question', 'Multi-hop Reasoning Question'}
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            domain = data["domain"]  # noqa F841
            language = data["language"]
            if language == "zh":
                continue
            query = data["query"]
            query_type_st.add(query["query_type"])
            if query["query_type"] not in ["Factual Question"]:
                continue
            ground_truth = data["ground_truth"]
            question = query["content"]
            answer = ground_truth["content"]
            # print(domain, language, question)
            # print(answer)
            # print()
            assert isinstance(question, str)
            assert isinstance(answer, str)

            questions.append(question)
            answers.append(answer)
    # print(f'query_type:', query_type_st)
    return questions, answers


def get_dragonball_info(*args, data_file="/home/hdd/dataset/kg-data/rgb/en.json"):
    print(data_file)
    assert file_exist(data_file), f"{data_file} not exist!"
    results = {arg: [] for arg in args}

    with open(data_file, "r") as f:
        for line in f:
            line_data = json.loads(line)
            for arg in args:
                results[arg].append(line_data.get(arg, None))

    return [results[arg] for arg in args]


def convert_dragonball_dataset_from_ccy(
    input_path="/home/yuanh/rag-cache/data/dragonball/ccy_2hop_limit30.json",
    output_path="/home/yuanh/rag-cache/depattn/cache/dragonball.json",
):

    data = read_json(input_path)

    for item in data:
        item["context"] = [v for v in item["retrieve_results"].values()]
        item["question"] = item["query"]
        item["ccy_response"] = item["response"]

        del item["retrieve_results"]
        del item["evidences"]
        del item["evidences_triplets"]
        del item["time_info"]
        del item["response"]
        del item["query"]

    save_to_json(output_path, data)


if __name__ == "__main__":

    questions, answers = get_dragonball_questions_answer()
    print(f"questions: {len(questions)}")
    print(f"answers: {len(answers)}")

    convert_dragonball_dataset_from_ccy()
