from utils.utils import parse_num, parse_str, file_exist
from llama_index.core.utils import print_text
import numpy as np


def parse_log(log_file):

    q_list = parse_str(log_file, start='start processing query_')

    ret = parse_num(log_file, 'label_', int, 100)
    q_id = [x[0] for x in ret]
    q_ans = [x[1:] for x in ret]
    return q_list, q_id, q_ans


def parse_log_with_mode(log_path, mode):
    assert file_exist(log_path), log_path

    acc = parse_num(log_path, mode, float, 1)
    assert len(acc) > 0
    return acc


def parse_log_retrive_time(base_log_path, mode, info, num_log=10):
    for i in range(num_log):
        log_path = base_log_path + f'-{i}.log'
        if not file_exist(log_path):
            continue

        acc = parse_num(log_path, mode, float, 1)
        if len(acc) == 0:
            continue
        print(info + f'-{i}.log', round(sum(acc), 2))
    print()


def sum_split_list(input_list):
    dim = len(input_list[0])
    ret = []
    for i in range(dim):
        # print(dim, i, input_list)
        # print([row[i] for row in input_list])
        # print(sum([row[i] for row in input_list]))
        # print(type(sum([row[i] for row in input_list])))
        # round(23.23, 2)
        ret.append(round(sum([row[i] for row in input_list]), 2))
    return ret


def parse_log_time_cost(log_path):
    assert file_exist(log_path)
    time_list = parse_num(log_path, mode='time cost ', num=3)
    ret = sum_split_list(time_list)
    return ret


def parse_log_vector_time_cost(base_log_path, info, num_log=10):

    for i in range(num_log):
        log_path = base_log_path + f'-{i}.log'
        if not file_exist(log_path):
            continue

        time_list = parse_num(log_path,
                              mode=': embedding ',
                              start='retrieve',
                              num=3)

        if len(time_list) == 0:
            continue

        ret = sum_split_list(time_list)
        print(info + f'-{i}.log;', 'retrieve, embedding, query:', ret)
    print()


def parse_log_kg_time_cost(log_path):

    time_list = parse_num(log_path, mode='build_node', start='retrieve', num=4)

    ret = sum_split_list(time_list)
    return ret


def parse_vector_cost(base_log_path, info, num_log=10):

    for i in range(num_log):
        log_path = base_log_path + f'-{i}.log'
        if not file_exist(log_path):
            continue

        time_list = parse_num(log_path, mode='vector cost', num=4)
        if len(time_list) == 0:
            continue

        ret = sum_split_list(time_list)
        print(info + f'-{i}.log;',
              'vector_cost, embedding, search, cache_miss: ', ret)
    print()


def parse_kg_cost(base_log_path, info, num_log=10):

    for i in range(num_log):
        log_path = base_log_path + f'-{i}.log'
        if not file_exist(log_path):
            continue

        time_list = parse_num(log_path, mode='kg cost', num=5)
        if len(time_list) == 0:
            continue

        ret = sum_split_list(time_list)
        print(info + f'-{i}.log;',
              'kg_cost, keyword, search, cache_miss, build_node: ', ret)
    print()


if __name__ == '__main__':
    # parse accuracy
    # model = 'gemma:7b-instruct'
    # model = 'llama2:13b'
    # model = 'command-r:35b'
    round_ = 5
    model = 'llama3:8b'
    names = ['100k', '500k', '1m', '5m', '10m']
    round_query, round_generate, round_extract = [], [], []

    for i in range(round_):
        log_dir = f'./log/round{i}/'
        queries, generates, extracts = [], [], []
        for name in names:

            db = f'kelm_{name}'
            log_file = log_dir + f'baseline-kg-{model}-{db}.log'
            print(log_file)

            print(f'\n######### round({i}) kg-{model}-{db} ########')

            acc = parse_log_with_mode(log_file, 'accuracy:')
            # print(f'acc: {acc}')

            all, retrieve, generate = parse_log_time_cost(log_file)
            retrieve1, extract, query, build_node = parse_log_kg_time_cost(
                log_file)
            print(f'all: {all} (retrieve: {retrieve}, generate: {generate})')
            print(
                f'retrieve {retrieve} (extract: {extract}, query: {query}, build_node: {build_node})'
            )

            # assert abs(retrieve - retrieve1) <= 1
            assert abs(retrieve - retrieve1) <= 0.1
            assert build_node <= 0.1

            all = generate + extract + query
            queries.append(query)
            extracts.append(extract)
            generates.append(generate)

            print_text(
                f'{name} query {query/all:.2%}, extract {extract/all:.2%}, generate {generate/all:.2%}\n',
                color='green')
        round_query.append(queries)
        round_extract.append(extracts)
        round_generate.append(generates)

    print_text(f'\n######### {round_} round kg-{model}-{db} ########\n',
               color='red')
    avg_round_query = np.average(round_query, axis=0)
    avg_round_generate = np.average(round_generate, axis=0)
    avg_round_extract = np.average(round_extract, axis=0)

    print('round_time and avg_round_time')
    print(round_query, '\n', avg_round_query, '\n')
    print(round_generate, '\n', avg_round_generate, '\n')
    print(round_extract, '\n', avg_round_extract, '\n')

    all_time = np.sum([avg_round_query, avg_round_generate, avg_round_extract],
                      axis=0)
    print('all_time', all_time)

    round_query = avg_round_query / all_time * 100
    round_generate = avg_round_generate / all_time * 100
    round_extract = avg_round_extract / all_time * 100

    print(names)
    np.set_printoptions(precision=2)
    print_text(f'query avg rate {round_query}\n', color='green')
    print_text(f'generate avg rate {round_generate}\n', color='green')
    print_text(f'extract avg rate {round_extract}\n', color='green')
