from utils.base import parse_num, file_exist
# parse_str


def parse_log_with_mode(log_path, mode):
    assert file_exist(log_path), log_path
    acc = parse_num(log_path, mode, float, 1)
    return acc


def parse_label(log_path, mode):
    assert file_exist(log_path)
    all_labels = parse_num(log_path, mode, int, 100)
    return all_labels


def get_accuracy(labels):
    correct, wrong = [], []

    for label in labels:
        i = label[0]
        label = label[1:]
        if set(label) == {1}:
            correct.append(i)
        else:
            wrong.append(i)
    acc = len(correct) / len(labels)
    return acc, correct, wrong


if __name__ == '__main__':
    # parse accuracy

    # vector_acc = parse_log_with_mode(
    #     f'./log/{model}/baseline_vector_{model}-{i}.log', 'accuracy:')
    # kg_acc = parse_log_with_mode(f'./log/{model}/baseline_kg_{model}-{i}.log',
    #                              'accuracy:')
    # vector_kg_acc = parse_log_with_mode(
    #     f'./log/{model}/baseline_vector_kg_{model}-{i}.log', 'accuracy:')
    # cache_vector_kg_acc = parse_log_with_mode(
    #     f'./log/{model}/cache_vector_kg_{model}{sim}-{i}.log', 'accuracy:')

    vector_labels = parse_label('rag-exp.log', 'vector_rag, label_')
    graph_labels = parse_label('rag-exp.log', 'graph_rag, label_')
    hybrid_labels = parse_label('rag-exp.log', 'hybrid_rag, label_')

    print(len(vector_labels), vector_labels[:10])

    for x in hybrid_labels:
        print(x)

    vector_acc, vector_correct_id, vector_wrong_id = get_accuracy(
        vector_labels)
    graph_acc, graph_correct_id, graph_wrong_id = get_accuracy(graph_labels)
    hybrid_acc, hybrid_correct_id, hybrid_wrong_id = get_accuracy(
        hybrid_labels)
    print(
        f'Accuracy: graph {graph_acc:.3f}, vector {vector_acc:.3f}, hybrid {hybrid_acc:.3f}'
    )

    ids = set(graph_wrong_id) & set(vector_correct_id)
    ids = sorted(list(ids))
    print(f'kg wrong, vector correct\n{ids}\n')

    ids = set(vector_wrong_id) & set(graph_correct_id)
    ids = sorted(list(ids))
    print(f'vector wrong, kg correct\n{ids}\n')

    ids = set(vector_wrong_id) & set(graph_wrong_id) & set(hybrid_correct_id)
    ids = sorted(list(ids))
    print(f'vector wrong kg wrong, vector_kg correct\n{ids}\n')
