import argparse
from utils import get_accuracy
from utils import read_json, save_to_json

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--input',
                        type=str,
                        required=True,
                        help='dataset name.')

    args = parser.parse_args()

    print(args)

    # log_file = './cache/gpt/dep_ent10_pruning30_gpt.json0-10000'
    log_file = args.input
    from utils import file_exist
    assert file_exist(log_file)
    data = read_json(log_file)

    log_file_known = log_file + '_known'
    log_file_unknown = log_file + '_unknown'

    data_unknown = []
    data_known = []
    all_labels_unkonwn = []
    all_labels_known = []

    unknown_count = 0
    for item in data:
        if 0 in item['label']:
            # if 'insufficient information' in item['generated'].lower():
            all_labels_unkonwn.append(item['label'])
            item['accuracy'] = get_accuracy(all_labels_unkonwn)
            data_unknown.append(item)
            unknown_count += 1
        else:
            all_labels_known.append(item['label'])
            item['accuracy'] = get_accuracy(all_labels_known)
            data_known.append(item)
    print(f'total unknown answer is {unknown_count}')

    save_to_json(log_file_known, data_known)
    save_to_json(log_file_unknown, data_unknown)
