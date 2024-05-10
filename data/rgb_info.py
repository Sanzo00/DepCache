
import argparse
import json
import sys
import os
home_dir = os.path.expanduser('~')
data_dir = os.path.join(home_dir, 'rag-cache/data/rgb')


def get_rgb_docs(filename):
    instances = []
    all_doc = []
    with open(data_file,'r') as f:
        for line in f:
            instances.append(json.loads(line))
        for instance in instances:
            # id = instance['id']
            # query = instance['query']
            # answer = instance['answer']
            positive = instance['positive']
            negative = instance['negative']

            for pos in positive:
                all_doc += pos

            for neg in negative:
                all_doc += neg
    return all_doc


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--modelname', type=str, default='chatgpt',
        help='model name'
    )
    parser.add_argument(
        '--dataset', type=str, default='en',
        help='evaluetion dataset',
        choices=['en','zh','en_int','zh_int','en_fact','zh_fact']
    )
    args = parser.parse_args()

    instances = []
    
    data_file = os.path.join(data_dir, f'{args.dataset}.json')
    with open(data_file,'r') as f:
        for line in f:
            instances.append(json.loads(line))

    all_doc = ''

    for instance in instances:
        # print(instance.keys())
        id = instance['id']
        query = instance['query']
        answer = instance['answer']
        positive = instance['positive']
        negative = instance['negative']

        for pos in positive:
            all_doc += pos

        for neg in negative:
            all_doc += neg

        print(id, query)
        

    print(f'\n{args.dataset}.json has {len(instances)} records.')
    print(f'all_doc, length: {len(all_doc)}, word count: {len(all_doc.split(" "))}')




