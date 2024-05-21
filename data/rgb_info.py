import argparse
import json
import os

# def get_rgb_docs(filename):
#     instances = []
#     all_doc = []
#     with open(data_file, 'r') as f:
#         for line in f:
#             instances.append(json.loads(line))
#         for instance in instances:
#             # id = instance['id']
#             # query = instance['query']
#             # answer = instance['answer']
#             positive = instance['positive']
#             negative = instance['negative']

#             for pos in positive:
#                 all_doc += pos

#             for neg in negative:
#                 all_doc += neg
#     return all_doc

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dataset',
        type=str,
        default='en',
        help='evaluetion dataset',
        choices=['en', 'zh', 'en_int', 'zh_int', 'en_fact', 'zh_fact'])
    args = parser.parse_args()

    instances = []

    home_dir = os.path.expanduser('~')
    data_dir = os.path.join(home_dir, 'rag-cache/data/rgb')
    data_file = os.path.join(data_dir, f'{args.dataset}.json')

    with open(data_file, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    for instance in instances:
        # print(instance.keys())
        id = instance['id']
        query = instance['query']
        answer = instance['answer']
        positive = instance['positive']
        negative = instance['negative']
        print(id, query)
        print(f'positive {len(positive)} {[len(x) for x in positive]}')
        print(f'negative {len(negative)} {[len(x) for x in negative]}')
        print()
    print()

    positive_docs = [
        doc for instance in instances for doc in instance['positive']
    ]
    negative_docs = [
        doc for instance in instances for doc in instance['negative']
    ]
    all_docs = positive_docs + negative_docs
    print(
        f'positive_num: {len(positive_docs)}, negative_num: {len(negative_docs)}, all_doc_num: {len(all_docs)}'
    )

    alpha_count = [len(doc) for doc in all_docs]
    word_count = [len(doc.split(' ')) for doc in all_docs]
    print(f'alpha: {sum(alpha_count)}, word: {sum(word_count)}')
