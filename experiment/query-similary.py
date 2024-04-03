import os, json
from knowledge.cache import SimilarCache
import numpy as np


def test_query_similary(query_list):

    similar_list = []
    similar_query = {}

    # query_list = [
    # 'When is the funeral of Queen Elizabeth II?',
    # 'What is the date of the Wine OFF the Fox benefit concert?',]
    def echo(query):
        return [query]

    cache = SimilarCache('test_similary', echo, verbose=True)
    for query in query_list:
        similar, s_query = cache.test_similar(query)
        similar_list.append(similar)
        if similar >= 0.5:
            k = f'{similar:.3f}'
            if k not in similar_query:
                similar_query[k] = [(query, s_query)]
            else:
                similar_query[k].append((query, s_query))

    print(f'similar_list: {similar_list}')

    similar_query = sorted(similar_query.items(), key=lambda x: x[0])

    for k, v in similar_query:
        print(f'\n######similar {k}')
        for i, (x, y) in enumerate(v):
            print(f'num_{i} simiary {k}, {x}')
            print(f'num_{i} simiary {k}, {y}')
            print()

    for rate in np.arange(0, 1, 0.1):
        cache_hit = len([x for x in similar_list if x > rate])
        print(
            f'similary threshold: {rate:.1f}, cache_hit: {cache_hit}, {cache_hit/len(query_list):.3f}'
        )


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
    print(f'all_query: {len(all_query)}')
    test_query_similary(all_query)
