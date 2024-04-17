from utils.utils import parse_num, parse_str, file_exist


def parse_log(log_file):

    q_list = parse_str(log_file, start='start processing query_')

    ret = parse_num(log_file, 'label_', int, 100)
    q_id = [x[0] for x in ret]
    q_ans = [x[1:] for x in ret]
    return q_list, q_id, q_ans


def parse_log_with_mode(base_log_path, mode, info, num_log=10):
    for i in range(num_log):
        log_path = base_log_path + f'-{i}.log'
        # print(log_path)
        if not file_exist(log_path):
            continue

        acc = parse_num(log_path, mode, float, 1)
        if len(acc) == 0:
            continue
        print(info + f'-{i}.log', acc)
    print()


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
        ret.append(round(sum([row[i] for row in input_list]), 2))
    return ret


def parse_log_time_cost(base_log_path, info, num_log=10):

    for i in range(num_log):
        log_path = base_log_path + f'-{i}.log'
        if not file_exist(log_path):
            # print(f'{log_path} not exist!')
            continue

        time_list = parse_num(log_path, mode='time cost ', num=3)
        if len(time_list) == 0:
            continue

        ret = sum_split_list(time_list)
        print(info + f'-{i}.log;', 'time_cost, retrieve, generate:', ret)
    print()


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


def parse_log_kg_time_cost(base_log_path, info, num_log=10):

    for i in range(num_log):
        log_path = base_log_path + f'-{i}.log'
        if not file_exist(log_path):
            continue

        time_list = parse_num(log_path,
                              mode='build_node',
                              start='retrieve',
                              num=4)
        if len(time_list) == 0:
            continue

        ret = sum_split_list(time_list)
        print(info + f'-{i}.log;', 'retrieve, extract, query, build_node: ',
              ret)
    print()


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
    model = 'llama2:70b'
    model = 'gemma:7b-instruct'
    model = 'llama2:13b'
    model = 'command-r:35b'
    sim = '_1.0'
    parse_log_with_mode(f'./log/{model}/baseline_vector_{model}', 'accuracy:',
                        'baseline_vector')
    parse_log_with_mode(f'./log/{model}/baseline_kg_{model}', 'accuracy:',
                        'baseline_kg')
    parse_log_with_mode(f'./log/{model}/baseline_vector_kg_{model}',
                        'accuracy:', 'baseline_vector_kg')
    parse_log_with_mode(f'./log/{model}/cache_vector_kg_{model}{sim}',
                        'accuracy:', 'cache_vector_kg')

    # parse run time
    # parse_log_with_mode('./log/baseline_vector_{model}', 'engine, run_time', 'baseline_vector')
    # parse_log_with_mode('./log/baseline_kg_{model}', 'engine, run_time', 'baseline_kg')
    # parse_log_time_cost('./log/baseline_vector_kg_{model}', 'baseline_vector_kg')
    # parse_log_time_cost('./log/cache_vector_kg_{model}', 'cache_vector_kg')

    # time cost 1.79: retrieve 0.36 generate 1.43
    parse_log_time_cost(f'./log/{model}/baseline_vector_{model}',
                        'baseline_vector')
    parse_log_vector_time_cost(f'./log/{model}/baseline_vector_{model}',
                               'baseline_vector')

    parse_log_time_cost(f'./log/{model}/baseline_kg_{model}', 'baseline_kg')
    parse_log_kg_time_cost(f'./log/{model}/baseline_kg_{model}', 'baseline_kg')

    parse_log_time_cost(f'./log/{model}/baseline_vector_kg_{model}',
                        'baseline_vector_kg')
    parse_log_vector_time_cost(f'./log/{model}/baseline_vector_kg_{model}',
                               'baseline_vector_kg')
    parse_log_kg_time_cost(f'./log/{model}/baseline_vector_kg_{model}',
                           'baseline_vector_kg')

    parse_log_time_cost(f'./log/{model}/cache_vector_kg_{model}{sim}',
                        'cache_vector_kg')

    # parse_log_with_mode(f'./log/{model}/cache_vector_kg_{model}', 'custom_retrieve time', 'cache_vector_kg')

    # parse_log_retrive_time(f'./log/{model}/cache_vector_kg_{model}', 'custom_retrieve', 'cache_vector_kg')
    # parse_vector_cost(f'./log/{model}/cache_vector_kg_{model}', 'cache_vector_kg')
    # parse_kg_cost(f'./log/{model}/cache_vector_kg_{model}', 'cache_vector_kg')

    parse_log_time_cost(f'./log/{model}/cache_vector_kg_{model}{sim}',
                        f'cache_vector_kg{sim}')
    parse_log_retrive_time(f'./log/{model}/cache_vector_kg_{model}{sim}',
                           'custom_retrieve', f'cache_vector_kg{sim}')
    parse_vector_cost(f'./log/{model}/cache_vector_kg_{model}{sim}',
                      f'cache_vector_kg{sim}')
    parse_kg_cost(f'./log/{model}/cache_vector_kg_{model}{sim}',
                  f'cache_vector_kg{sim}')

    # parse_log_kg_time_cost(f'./log/{model}/cache_vector_kg_{model}', 'cache_vector_kg')

    # parse_log_vector_time_cost(f'./log/{model}/cache_vector_kg_{model}', 'cache_vector_kg')

    # vector cost 0.512, embedding 0.024, search 0.274, cache_miss 0.215
    # kg cost 2.680, keyword 2.679, search 0.000, cache_miss 0.000, buld_node 0.000

    # parse_log_time_cost('./log/baseline_kg_{model}', 'baseline_kg')
    # parse_log_with_mode('./log/baseline_vector_kg_{model}', 'engine, run_time', 'baseline_vector_kg')
    # parse_log_with_mode('./log/cache_vector_kg_{model}', 'engine, run_time', 'cache_vector_kg')

    # parse_log_time_cost('./log/baseline_kg_{model}', 'baseline_kg')
    # parse_log_with_mode('./log/baseline_vector_kg_{model}', 'engine, run_time', 'baseline_vector_kg')
    # parse_log_with_mode('./log/cache_vector_kg_{model}', 'engine, run_time', 'cache_vector_kg')

    # kg_time = parse_num(f'./log/{model}/baseline_kg_llama2:70b-1.log', mode='time cost ', num=3)

    # vector_kg_time = parse_num(f'./log/{model}/baseline_vector_kg_llama2:70b-2.log', mode='time cost ', num=3)

    # cache_kg_time = parse_num(f'./log/{model}/cache_vector_kg_llama2:70b-2.log', mode='time cost ', num=3)

    # print(baseline_vector_log[0])

    # log_file = './log/baseline_kg_llama2:70b-1.log'
    # baseline_kg_log = parse_log(log_file)

    # log_file = './log/baseline_vector_kg_llama2:70b-2.log'
    # baseline_vector_kg_log = parse_log(log_file)

    # log_file = './log/cache_vector_kg_llama2:70b-1.log'
    # cacje_vector_kg_log = parse_log(log_file)
