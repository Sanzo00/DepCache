import os, json
from database.cache import SimilarCache
import numpy as np

if __name__ == '__main__':

    home_dir = os.path.expanduser("~")
    rgb_data_path = os.path.join(home_dir, "./rag-cache/database/data/en.json")
    print(rgb_data_path)

    # read rgb data
    instances = []
    with open(rgb_data_path, 'r') as f:
        for line in f:
            instances.append(json.loads(line))

    all_query = [instance['query'] for instance in instances]
    print(f'query_num: {len(all_query)}')

    positive_doc = [
        doc for instance in instances for doc in instance['positive']
    ]
    negative_doc = [
        doc for instance in instances for doc in instance['negative']
    ]
    all_doc = positive_doc + negative_doc
    print(f'positive_num: {len(positive_doc)}')
    print(f'negative_num: {len(negative_doc)}')
    print(f'all_doc_num: {len(all_doc)}')

    alpha_count = [len(doc) for doc in all_doc]
    word_count = [len(doc.split(' ')) for doc in all_doc]
    print(f'alpha: {sum(alpha_count)}')
    print(f'word: {sum(word_count)}')
