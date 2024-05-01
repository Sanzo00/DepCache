from utils.utils import parse_num, parse_str, file_exist, isfile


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


if __name__ == '__main__':
    # parse accuracy
    model = 'llama2:70b'
    model = 'llama2:13b'
    model = 'command-r:35b'
    sim = '_1.0'
    model = 'gemma:7b-instruct'

    doc_ids = parse_vector_doc_id(
        f'./log/{model}/baseline_vector_{model}-1.log')
    print(len(doc_ids))

    id_set = set()
    prefix = 0
    for id in doc_ids:
        if id[0] in id_set or id[1] in id_set:
            prefix += 1
        id_set.add(id[0])
        id_set.add(id[1])

    print(f'prefix: {prefix}, rate: {prefix/len(doc_ids):.1%}')
