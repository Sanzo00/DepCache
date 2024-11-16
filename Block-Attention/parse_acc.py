from utils import read_json
from utils import get_accuracy
from utils import save_to_json


def change_id(src_file, dst_file):
    # Set the id field in the dst file to the value of the src file
    src_data = read_json(file_path=src_file)
    dst_data = read_json(file_path=dst_file)

    for i, (src_d, dst_d) in enumerate(zip(src_data, dst_data)):
        assert src_d['question'] == dst_d['question']
        dst_data[i]['id'] = src_d['id']
    save_to_json(dst_file, dst_data)


if __name__ == '__main__':

    # change_id('./cache/rgb/rgb_ent10_limit10.json', './cache/rgb/rgb_ent10_limit10_Meta-Llama-3-8B-Instruct.json')

    # rgb train data
    train_data = read_json(file_path='./cache/rgb/train.json')
    test_data = read_json(file_path='./cache/rgb/test.json')

    train_ids = set([item['id'] for item in train_data])
    test_ids = set([item['id'] for item in test_data])
    assert len(train_ids) + len(test_ids) == 300

    train_labels = [item['label'] for item in train_data]
    test_labels = [item['label'] for item in test_data]

    print("gpt accuracy")
    print("train accuracy:", get_accuracy(train_labels))
    print("test accuracy:", get_accuracy(test_labels))

    # llama-3-8b-instruct log
    file = './cache/rgb/rgb_ent10_limit10_Meta-Llama-3-8B-Instruct.json'
    data = read_json(file_path=file)
    train_labels = []
    test_labels = []
    for item in data:
        if item['id'] in train_ids:
            train_labels.append(item['label'])
        else:
            test_labels.append(item['label'])

    print("llama-3-8b-instruct accuracy")
    print("train accuracy:", get_accuracy(train_labels))
    print("test accuracy:", get_accuracy(test_labels))
