import json
import os

from data.paths import RGB_DATAPATH
from utils import file_exist


def concat_strings_in_list(input_list):
    if not isinstance(input_list, list):
        raise ValueError("The input must be a list.")

    if isinstance(input_list[0], list):
        input_list = [" ".join(sublist) for sublist in input_list]

    assert all(isinstance(item, str) for item in input_list)
    return input_list


def get_rgb_info(file="en"):
    data_file = os.path.join(RGB_DATAPATH, f"{file}.json")
    assert file_exist(data_file), f"{data_file} not exist!"

    texts = []
    questions = []
    answers = []
    with open(data_file, "r") as f:
        for line in f:
            instance = json.loads(line)
            if file == "en_fact":
                pos_text = " ".join(concat_strings_in_list(instance["positive"]))
                neg_text = " ".join(concat_strings_in_list(instance["negative"]))
                texts.append(pos_text + "\n" + neg_text)
            else:
                texts += concat_strings_in_list(instance["positive"])
                texts += concat_strings_in_list(instance["negative"])
            questions.append(instance["query"])
            answers.append(instance["answer"])

    alpha_count = sum([len(x) for x in texts])
    word_count = sum([len(x.split(" ")) for x in texts])
    print(f"texts: {len(texts)}, alpha: {alpha_count}, word_count: {word_count}")

    data_info = {
        "texts": texts,
        "questions": questions,
        "answers": answers,
    }

    return data_info


if __name__ == "__main__":

    # choices=["en", "zh", "en_int", "zh_int", "en_fact", "zh_fact"],

    rgb_info = get_rgb_info("en")
    print(len(rgb_info["texts"]), len(rgb_info["questions"]), len(rgb_info["answers"]))

    rgb_info = get_rgb_info("en_refine")
    print(len(rgb_info["texts"]), len(rgb_info["questions"]), len(rgb_info["answers"]))

    rgb_info = get_rgb_info("en_int")
    print(len(rgb_info["texts"]), len(rgb_info["questions"]), len(rgb_info["answers"]))
