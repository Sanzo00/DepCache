import argparse
import json
import os

from llama_index.core import Document

from data.paths import RGB_DATAPATH
from utils import file_exist, read_json, save_to_json
from utils.generate_question import (
    generate_retrieve_with_similar_question,
    generate_similar_question,
    set_chatbot,
)

home_dir = os.path.expanduser("~")


def get_rgb_instances(data_file):
    assert file_exist(data_file), f"{data_file} not exist!"
    instances = []
    with open(data_file, "r") as f:
        for line in f:
            instances.append(json.loads(line))
    return instances


def get_rgb_docs(data_file):
    assert file_exist(data_file), f"{data_file} not exist!"
    instances = []
    with open(data_file, "r") as f:
        for line in f:
            instances.append(json.loads(line))

    text_list = []
    for instance in instances:
        # text_list += instance['positive']
        # text_list += instance['negative']
        text_list += concat_strings_in_list(instance["positive"])
        text_list += concat_strings_in_list(instance["negative"])

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(" ")) for x in text_list])
    print(
        f"text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}"
    )

    # build document for llamaindex
    rgb_docs = [Document(text=t) for t in text_list]
    return rgb_docs


def get_rgbintegration_docs(data_file):
    assert file_exist(data_file), f"{data_file} not exist!"
    instances = []
    with open(data_file, "r") as f:
        for line in f:
            instances.append(json.loads(line))

    text_list = []
    for instance in instances:
        # text_list += instance['positive']
        # text_list += instance['negative']
        text_list += concat_strings_in_list(instance["positive"])
        # text_list += concat_strings_in_list(instance['negative'])

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(" ")) for x in text_list])
    print(
        f"text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}"
    )

    # build document for llamaindex
    rgb_docs = [Document(text=t) for t in text_list]
    return rgb_docs


def get_rgb_docs_str(name="en"):
    data_file = os.path.join(RGB_DATAPATH, f"{name}.json")
    assert file_exist(data_file), f"{data_file} not exist!"
    instances = []
    with open(data_file, "r") as f:
        for line in f:
            instances.append(json.loads(line))

    text_list = []
    for instance in instances:
        # text_list += instance['positive']
        # text_list += instance['negative']
        text_list += concat_strings_in_list(instance["positive"])
        text_list += concat_strings_in_list(instance["negative"])

    alpha_count = sum([len(x) for x in text_list])
    word_count = sum([len(x.split(" ")) for x in text_list])
    print(
        f"{name} text_list: {len(text_list)}, alpha: {alpha_count}, word_count: {word_count}"
    )

    return text_list


def concat_strings_in_list(input_list):
    if not isinstance(input_list, list):
        raise ValueError("The input must be a list.")

    if all(isinstance(item, str) for item in input_list):
        return input_list
    elif all(isinstance(item, list) for item in input_list):
        result = [" ".join(sublist) for sublist in input_list]
        return result
    else:
        raise ValueError(
            "The items in the list must either all be strings or all be lists."
        )


def get_rgb_questions_answer(file="en"):
    rgb_data_path = os.path.join(RGB_DATAPATH, f"{file}.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"

    # read rgb data
    questions = []
    answers = []
    with open(rgb_data_path, "r", encoding="utf-8") as f:
        for line in f:
            # print(json.loads(line).keys())
            questions.append(json.loads(line)["query"])
            answers.append(json.loads(line)["answer"])
    return questions, answers


def get_rgb_questions_answer_docs(file="en"):
    rgb_data_path = os.path.join(RGB_DATAPATH, f"{file}.json")
    assert file_exist(rgb_data_path), f"{rgb_data_path} not exist!"

    # read rgb data
    questions = []
    answers = []
    docs = []
    with open(rgb_data_path, "r", encoding="utf-8") as f:
        for line in f:
            # print(json.loads(line).keys())
            questions.append(json.loads(line)["query"])
            answers.append(json.loads(line)["answer"])

            p_doc = concat_strings_in_list(json.loads(line)["positive"])
            n_doc = concat_strings_in_list(json.loads(line)["negative"])

            # p_doc = json.loads(line)['positive']
            # n_doc = json.loads(line)['negative']

            # print(len(p_doc))
            # print(len(n_doc))
            docs.append(p_doc + n_doc)

    return questions, answers, docs


def get_rgb_info(*args, data_file="/home/hdd/dataset/kg-data/rgb/en.json"):
    print(data_file)
    assert file_exist(data_file), f"{data_file} not exist!"
    results = {arg: [] for arg in args}

    with open(data_file, "r") as f:
        for line in f:
            line_data = json.loads(line)
            for arg in args:
                results[arg].append(line_data.get(arg, None))

    return [results[arg] for arg in args]


def generate_question(num=5):
    # generate similary question
    questions, _ = get_rgb_questions_answer("en")
    output_path = "./rgb/en_sim.json"
    set_chatbot("deepseek")
    generate_similar_question(questions=questions, output_path=output_path, num=num)

    # generate similary retrieve dataset
    retrieve_input_path = f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30.json"
    retrieve_output_path = (
        f"{home_dir}/rag-cache/depattn/cache/rgb_ent10_pruning30_similary.json"
    )
    generate_retrieve_with_similar_question(
        retrieve_input_path, retrieve_output_path, output_path
    )


if __name__ == "__main__":

    # generate_question(num=5)

    q1, a1 = get_rgb_questions_answer("en")
    q2, a2 = get_rgb_questions_answer("en_refine")

    d1 = get_rgb_docs_str("en")
    d2 = get_rgb_docs_str("en_refine")

    d1 = set(d1)
    d2 = set(d2)
    print(len(d2 - d1))

    print(len(d1), len(d2))

    q1, a1, d1 = get_rgb_questions_answer_docs("en_refine")
    print(len(d1))
    print([len(d) for d in d1[:10]])

    exit(0)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        default="en",
        help="evaluetion dataset",
        choices=["en", "zh", "en_int", "zh_int", "en_fact", "zh_fact"],
    )
    args = parser.parse_args()

    # en text_list: 11641, alpha: 10603735, word_count: 1842295
    # en_int text_list: 4139, alpha: 5037827, word_count: 868647
    # get_rgb_docs_str(name='en')
    # get_rgb_docs_str(name='en_int')

    instances = []

    home_dir = os.path.expanduser("~")
    data_dir = os.path.join(home_dir, "rag-cache/data/rgb")
    data_file = os.path.join(data_dir, f"{args.dataset}.json")

    with open(data_file, "r") as f:
        for line in f:
            instances.append(json.loads(line))

    for instance in instances:
        # print(instance.keys())
        id = instance["id"]
        query = instance["query"]
        answer = instance["answer"]
        positive = instance["positive"]
        negative = instance["negative"]
        print(id, query)
        print(f"positive {len(positive)} {[len(x) for x in positive]}")
        print(f"negative {len(negative)} {[len(x) for x in negative]}")
        print()
    print()

    positive_docs = [doc for instance in instances for doc in instance["positive"]]
    negative_docs = [doc for instance in instances for doc in instance["negative"]]
    all_docs = positive_docs + negative_docs
    print(
        f"questions: {len(instances)}, positive_num: {len(positive_docs)}, negative_num: {len(negative_docs)}, all_doc_num: {len(all_docs)}"
    )

    alpha_count = [len(doc) for doc in all_docs]
    word_count = [len(doc.split(" ")) for doc in all_docs]
    print(f"alpha: {sum(alpha_count)}, word: {sum(word_count)}")
    # print(all_docs[0])
