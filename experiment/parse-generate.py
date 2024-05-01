from utils.utils import parse_num, file_exist, isfile


def parse_vector_doc_id(filename):
    assert file_exist(filename), f'{filename} not exist!'
    assert isfile(filename), f'{filename} not a file!'

    lines = []
    with open(filename) as f:
        lines = f.readlines()

    doc_ids = []
    for i in range(len(lines)):
        if 'vector retrreve node id:' in lines[i]:
            ids = [lines[i + 1][-36:], lines[i + 2][-36:]]
            doc_ids.append(ids)
            i += 3

    return doc_ids


# total_duration: 958.997ms, load, prompt, eval: (0.833, 408.810, 538.488)ms


def parse_duration_time(log_path):
    all_time = []
    if not file_exist(log_path):
        assert False

    time_list = parse_num(log_path,
                          mode='total_duration: ',
                          start='total_duration',
                          num=4)

    all_time.append(time_list)
    return all_time


def parse_tokens(log_path):
    all_time = []
    if not file_exist(log_path):
        assert False

    time_list = parse_num(log_path,
                          mode='total_duration: ',
                          start='total_duration',
                          num=4)

    all_time.append(time_list)
    return all_time


def parse_tokens(base_log_path, info, num_log=10):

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


# prompt_eval_count: 692 tokens, eval_count: 42 tokens

if __name__ == '__main__':
    # parse accuracy
    model = 'llama2:70b'
    model = 'llama2:13b'
    model = 'command-r:35b'
    sim = '_1.0'
    model = 'gemma:7b-instruct'
    db = 'rgb_llama2_70b'

    file = f'./motivation/{model}/baseline-vector_{model}-{db}.log'

    id_set = set()
    prefix = 0
    for id in doc_ids:
        if id[0] in id_set or id[1] in id_set:
            prefix += 1
        id_set.add(id[0])
        id_set.add(id[1])

    print(f'prefix: {prefix}, rate: {prefix/len(doc_ids):.1%}')
