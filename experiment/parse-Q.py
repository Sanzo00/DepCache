from utils.base import parse_num, parse_str, file_exist


def parse_log_with_mode(log_path, mode):
    assert file_exist(log_path), log_path
    acc = parse_num(log_path, mode, float, 1)
    return acc


def parse_label(log_path, mode):
    assert file_exist(log_path)
    all_labels = parse_num(log_path, mode, int, 100)
    return all_labels


def get_correct_wrong_Q(labels):
    correct, wrong = [], []

    for i, label in enumerate(labels):
        label = label[1:]
        if (i == 68):
            print(i, label, set(label) == {1})
        if set(label) == {1}:
            correct.append(i)
        else:
            wrong.append(i)
            # print(i, label, set(label))
    return correct, wrong


if __name__ == '__main__':
    # parse accuracy
    model = 'gemma:7b-instruct'
    model = 'llama2:13b'
    model = 'command-r:35b'
    model = 'llama2:70b'
    sim = '_1.0'

    i = 2

    vector_acc = parse_log_with_mode(
        f'./log/{model}/baseline_vector_{model}-{i}.log', 'accuracy:')
    kg_acc = parse_log_with_mode(f'./log/{model}/baseline_kg_{model}-{i}.log',
                                 'accuracy:')
    vector_kg_acc = parse_log_with_mode(
        f'./log/{model}/baseline_vector_kg_{model}-{i}.log', 'accuracy:')
    cache_vector_kg_acc = parse_log_with_mode(
        f'./log/{model}/cache_vector_kg_{model}{sim}-{i}.log', 'accuracy:')

    print(f'ACC: vector {vector_acc}, kg {kg_acc}, vector_kg {vector_kg_acc}')

    vector_labels = parse_label(
        f'./log/{model}/baseline_vector_{model}-{i}.log', 'label_')
    kg_labels = parse_label(f'./log/{model}/baseline_kg_{model}-{i}.log',
                            'label_')
    vector_kg_labels = parse_label(
        f'./log/{model}/baseline_vector_kg_{model}-{i}.log', 'label_')

    print(len(vector_labels), len(kg_labels), len(vector_kg_labels))
    assert len(vector_labels) == len(kg_labels) == len(vector_kg_labels)

    vector_correct_id, vector_wrong_id = get_correct_wrong_Q(vector_labels)
    kg_correct_id, kg_wrong_id = get_correct_wrong_Q(kg_labels)
    vector_kg_correct_id, vector_kg_wrong_id = get_correct_wrong_Q(
        vector_kg_labels)

    print('kg wrong, vector correct')
    ids = set(kg_wrong_id) & set(vector_correct_id)
    ids = sorted(list(ids))
    print(ids)

    print('vector wrong, kg correct')
    ids = set(vector_wrong_id) & set(kg_correct_id)
    ids = sorted(list(ids))
    print(ids)
    # print(kg_correct_id)

    print('vector wrong kg wrong, vector_kg correct')
    ids = set(vector_wrong_id) & set(kg_wrong_id) & set(vector_kg_correct_id)
    ids = sorted(list(ids))
    print(ids)
