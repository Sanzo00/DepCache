from utils.base import parse_num, file_exist
import numpy as np


def parse_log_with_mode(log_path, mode, num=1):
    assert file_exist(log_path), log_path
    ret = parse_num(log_path, mode, float, num)
    return ret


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


def statics_list(times):
    times = np.array(times)
    avg_times = np.average(times, axis=0)
    var_times = np.var(times, axis=0)
    return avg_times, var_times


if __name__ == '__main__':
    # log_file = './log/rag-exp.log'
    # Accuracy: graph 0.577, vector 0.787, hybrid 0.820

    log_file = './log/rag-exp1.log'
    log_file = 'log/neo4j-10q.log'

    # Accuracy: graph 0.553, vector 0.790, hybrid 0.823

    vector_labels = parse_label(log_file, 'vector_rag, label_')
    graph_labels = parse_label(log_file, 'graph_rag, label_')
    hybrid_labels = parse_label(log_file, 'hybrid_rag, label_')

    # for x in hybrid_labels:
    #     print(x)

    vector_acc, vector_correct_id, vector_wrong_id = get_accuracy(
        vector_labels)
    graph_acc, graph_correct_id, graph_wrong_id = get_accuracy(graph_labels)
    hybrid_acc, hybrid_correct_id, hybrid_wrong_id = get_accuracy(
        hybrid_labels)
    print(
        f'Accuracy: graph {graph_acc:.3f}, vector {vector_acc:.3f}, hybrid {hybrid_acc:.3f}\n'
    )

    # run_time, retrieve, generation
    graph_runtime = parse_log_with_mode(log_file,
                                        'graph_rag: run_time ',
                                        num=3)
    vector_runtime = parse_log_with_mode(log_file,
                                         'vector_rag: run_time ',
                                         num=3)
    hybrid_runtime = parse_log_with_mode(log_file,
                                         'hybrid_rag: run_time ',
                                         num=3)

    # import numpy as np
    # def average_list(times):
    #     times = np.array(times)
    #     print(times.shape)
    #     avg_times = np.average(times, axis=0)
    #     print(avg_times.shape)
    #     print(avg_times)

    avg_graph_time, var_graph_time = statics_list(graph_runtime)
    avg_vector_time, var_vector_time = statics_list(vector_runtime)
    avg_hybrid_time, var_hybrid_time = statics_list(hybrid_runtime)

    # np.set_printoptions(precision=3)


    def get_print_info(times, names):
        ret = []
        for ts, name in zip(times, names):
            ret.append(f'{name} {ts:.3f}s')
        ret = ', '.join(ret)
        return ret

    print("\ngraph_rag: {}".format(
        get_print_info(avg_graph_time, ["run_time", "retrieve", "generate"])))
    print("\nvector_rag: {}".format(
        get_print_info(avg_vector_time, ["run_time", "retrieve", "generate"])))
    print("\nhybrid_rag: {}".format(
        get_print_info(avg_hybrid_time, ["run_time", "retrieve", "generate"])))

    # retrieve 7.240, entities 6.076, query 0.024, clean_query 0.290, postprocess 0.850
    graph_retrieve = parse_log_with_mode(log_file,
                                         'graph_rag_retrieve retrieve ',
                                         num=5)

    # retrieve 0.444, embedding 0.027, query 0.417
    vector_retrieve = parse_log_with_mode(log_file,
                                          'vector_rag_retrieve retrieve ',
                                          num=3)

    # retrieve 5.404, v_embed 0.023, g_entities 4.503, v_query 0.135, g_query 0.253, g_clean_query 0.021, g_post 0.467, combine 0.000
    hybrid_retrieve = parse_log_with_mode(log_file,
                                          'hybrid_rag_retrieve retrieve ',
                                          num=8)

    avg_graph_retrieve, var_graph_retrieve = statics_list(graph_retrieve)
    avg_vector_retrieve, var_vector_retrieve = statics_list(vector_retrieve)
    avg_hybrid_retrieve, var_hybrid_retrieve = statics_list(hybrid_retrieve)

    # 1710.252ms, load, prompt, eval: (2.675, 742.702, 828.323)ms

    all_generation_times = parse_log_with_mode(log_file,
                                               'total_duration: ',
                                               num=4)

    graph_generation, vector_generation, hybrid_generation = [], [], []

    # print(len(all_generation_times))

    for i in range(0, len(all_generation_times), 7):
        graph_generation.append(all_generation_times[i + 2])
        vector_generation.append(all_generation_times[i + 3])
        # print(i, i+6, len(all_generation_times))
        hybrid_generation.append(all_generation_times[i + 6])

    avg_graph_generation, var_graph_generation = statics_list(graph_generation)
    avg_vector_generation, var_vector_generation = statics_list(
        vector_generation)
    avg_hybrid_generation, var_hybrid_generation = statics_list(
        hybrid_generation)

    print("\ngraph_rag: {}".format(
        get_print_info(avg_graph_generation / 1000,
                       ["all", "load", 'prompt', 'decoding'])))
    print("\nvector_rag: {}".format(
        get_print_info(avg_vector_generation / 1000,
                       ["all", "load", 'prompt', 'decoding'])))
    print("\nhybrid_rag: {}".format(
        get_print_info(avg_hybrid_generation / 1000,
                       ["all", "load", 'prompt', 'decoding'])))

    # print('graph_generation')
    # for x in hybrid_generation[:10]:
    #     print(x)

    print("\ngraph_rag: {}".format(
        get_print_info(
            avg_graph_retrieve,
            ["retrieve", 'entities', 'query', 'clean_query', 'postprocess'])))
    print("\nvector_rag: {}".format(
        get_print_info(avg_vector_retrieve,
                       ["retrieve", 'embedding', 'query'])))
    print("\nhybrid_rag: {}".format(
        get_print_info(avg_hybrid_retrieve, [
            "retrieve", 'v_embed', 'g_entities', 'v_query', '\ng_query',
            'g_clean_query', 'g_post', 'combine'
        ])))

    ids = set(graph_wrong_id) & set(vector_correct_id)
    ids = sorted(list(ids))
    print(f'\nkg wrong, vector correct\n{ids}')

    ids = set(vector_wrong_id) & set(graph_correct_id)
    ids = sorted(list(ids))
    print(f'\nvector wrong, kg correct\n{ids}')

    ids = set(vector_wrong_id) & set(graph_wrong_id) & set(hybrid_correct_id)
    ids = sorted(list(ids))
    print(f'\nvector wrong kg wrong, vector_kg correct\n{ids}')
