
import argparse
import json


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
    with open(f'./data/{args.dataset}.json','r') as f:
        for line in f:
            instances.append(json.loads(line))
    if 'en' in args.dataset:
        resultpath = 'result-en'
    elif 'zh' in args.dataset:
        resultpath = 'result-zh'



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




