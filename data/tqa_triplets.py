# import argparse
# import json
# import os
# from utils import file_exist
# from llama_index.core import Document
# from data.paths import RGB_DATAPATH, TQA_TRAIN_DATAPATH, TQA_TEST_DATAPATH # noqa
# import random
# import numpy as np
# from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedModel, AutoModel
# import torch


def escape_str(value: str) -> str:
    if not value or len(value) == 0:
        return value

    patterns = {
        '"': " ",
        '{': "",
        '}': "",
    }
    for pattern in patterns:
        if pattern in value:
            value = value.replace(pattern, patterns[pattern])
    if value[0] == " " or value[-1] == " ":
        value = value.strip()
    value = ' '.join(value.split())
    return value


if __name__ == '__main__':
    # questions, answers, documents, ids = get_tqa_train_instances()
    # tqa train has 78785 item
    # load 78785 questions.
    # load 78785 answers.
    # load 7878500 documents.
    # load 7878500 ids.
    # documents min/max/avg length: 201/2510/609.6103345814558
    query_triplet_file = './tq_triplets.json'
    from utils import read_json, save_to_json
    triplet_list = read_json(query_triplet_file)
    all_triplets = []
    for k, v in triplet_list.items():
        for doc_triplet in v:
            all_triplets.extend(doc_triplet)
    print(len(triplet_list))
    print(len(all_triplets))

    filter_triplets = []
    for i, triplet in enumerate(all_triplets):
        assert isinstance(triplet, list)
        if len(triplet) != 3:
            print(triplet)
            continue
        if any(isinstance(elem, list) for elem in triplet):
            print(triplet)
            continue

        # assert len(triplet) == 3, triplet
        triplet = tuple(str(x) for x in triplet)
        triplet = tuple(escape_str(x) for x in triplet)
        triplet = tuple(x.capitalize() for x in triplet)

        if any(elem.lower() in ['', 'null', 'none', "", "unknown"]
               for elem in triplet):
            continue
        if any(elem.lower().startswith('unknown') for elem in triplet):
            continue
        x, y, z = triplet
        if len(x) >= 256 or len(z) >= 256:
            continue
        filter_triplets.append(triplet)

    triplet_file = './triplets/tqa_triplets.json'
    # doc_triplet = list(set(doc_triplet))
    save_to_json(triplet_file, filter_triplets)
