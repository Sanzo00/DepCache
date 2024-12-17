# from llama_index.core.utils import print_text
import argparse
# import logging
# import random  # noqa
# from data.rgb_info import get_rgb_questions_answer
# from data.multihop_info import get_multihop_questions_answer, get_multihop_infer_questions_answer
# from database.nebulagraph import NebulaDB
# from database.entitiesdb import EntitiesDB
# from llama_index.core.utils import print_text
from utils import get_accuracy, checkanswer

# from chatgpt import ChatGPT
# from sklearn.model_selection import train_test_split
from utils import read_json, save_to_json

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--model",
                        type=str,
                        default="/home/hdd/model/Meta-Llama-3-8B")
    parser.add_argument("--gpt",
                        action="store_true",
                        help="use gpt to generate groundtruth.")

    parser.add_argument("--dataset", type=str, default="rgb")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=30,
                        help='number of triples retrieved for each entity')
    args = parser.parse_args()

    if args.db is None:
        args.db = args.dataset

    print(args)

    model_name = args.model.split('/')[-1]

    log_file = f'./cache/{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}_gpt.json'
    data = read_json(log_file)
    log_file_unknown = f'./cache/{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}_gpt_unknown.json'
    log_file_known = f'./cache/{args.dataset}_ent{args.ent}_limit{args.limit}_{model_name}_gpt_known.json'

    data_unknown = []
    data_known = []
    all_labels_unkonwn = []
    all_labels_known = []

    unknown_count = 0
    for item in data:
        if 'insufficient information' in item['generated'].lower():
            all_labels_unkonwn.append(item['label'])
            item['accuracy'] = get_accuracy(all_labels_unkonwn)
            data_unknown.append(item)
            unknown_count += 1
        else:
            all_labels_known.append(item['label'])
            item['accuracy'] = get_accuracy(all_labels_known)
            data_known.append(item)
    print(f'total unknown answer is {unknown_count}')

    save_to_json(log_file_known, data_known)
    save_to_json(log_file_unknown, data_unknown)
