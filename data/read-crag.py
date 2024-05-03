import json


def read_json_file(file_path):
    instances = []
    with open(file_path, 'r') as f:
        line_cnt = 0
        for line in f:
            instances.append(json.loads(line))
            line_cnt += 1

            if line_cnt > 10:
                break
    return instances


def print_instance(instance):
    for k, v in instance.items():
        if k == 'search_results':
            print(f'key:({k}), value: ({type(v)})', len(v), type(v[0]),
                  v[0].keys())
        else:
            print(f'key:({k}), value: ({v})')


if __name__ == '__main__':

    # file_path = './CRAG/crag_task_1_v2/crag_task_1_v2.jsonl'
    file_path = './CRAG/crag_task_3_v2/crag_task_3_v2_0.jsonl'

    instances = read_json_file(file_path)

    print(len(instances))
    print(instances[0].keys())

    print_instance(instances[0])
    # print_instance(instances[5])
    # print_instance(instances[9])
