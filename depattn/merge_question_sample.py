from utils import read_json, save_to_json
from utils import checkanswer, get_accuracy

input_json = [
    # './cache/dep_ent10_pruning30.json0-100',
    # './cache/dep_ent10_pruning30.json100-3333',
    # './cache/dep_ent10_pruning30.json3333-6666',
    # './cache/dep_ent10_pruning30.json6666-10000',

    './cache/gpt/dep_ent10_pruning30_gpt.json_0-1000',
    './cache/gpt/dep_ent10_pruning30_gpt.json_1000-2000',
    './cache/gpt/dep_ent10_pruning30_gpt.json_2000-3000',
]

# output_json = './cache/dep_ent10_pruning30.json0-10000'
# output_json = './cache/gpt/dep_ent10_pruning30_gpt.json0-10000'
output_json = './cache/gpt/tqa_dep_ent10_pruning30_gpt.json0-40000_known'

all_data = []
all_questions = set()
id = 0
all_labels = []
for file in input_json:
    data = read_json(file)
    print(f'read {len(data)} from {file}')

    for i, item in enumerate(data):
        if item['question'] in all_questions:
            continue
        all_questions.add(item['question'])
        item['id'] = id
        if 'answer' in item and 'generated' in item:
            all_labels.append(checkanswer(item['generated'], item['answer']))
            item['accuracy'] = get_accuracy(all_labels)

        all_data.append(item)
        id += 1

print(f'total {len(all_data)} data.')
save_to_json(output_json, all_data)
