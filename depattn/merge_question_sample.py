from utils import read_json, save_to_json

input_json = [
    # './cache/tqa/tqa_ent10_limit10.json_0-3000',
    # './cache/tqa/tqa_ent10_limit10.json_3000-3200',
    # './cache/tqa/tqa_ent10_limit10.json_3200-3400',
    # './cache/tqa/tqa_ent10_limit10.json_3400-3600',
    # './cache/tqa/tqa_ent10_limit10.json_3600-4000',
    # './cache/tqa/tqa_ent10_limit10.json_4000-4200',
    # './cache/tqa/tqa_ent10_limit10.json_4200-4400',
    # './cache/tqa/tqa_ent10_limit10.json_4400-4600',
    # './cache/tqa/tqa_ent10_limit10.json_4600-4800',
    # './cache/tqa/tqa_ent10_limit10.json_4800-5000',
    './cache/tqa/tqa_ent10_limit10.json_0-5000',
    './cache/tqa/tqa_ent10_limit10.json_5000-5200',
    './cache/tqa/tqa_ent10_limit10.json_5200-5400',
    './cache/tqa/tqa_ent10_limit10.json_5400-5600',
    './cache/tqa/tqa_ent10_limit10.json_5600-5800',
    './cache/tqa/tqa_ent10_limit10.json_5800-6000',
]

output_json = './cache/tqa/tqa_ent10_limit10.json_0-6000'

all_data = []
all_questions = set()
id = 0
for file in input_json:
    data = read_json(file)
    print(f'read {len(data)} from {file}')

    for i, item in enumerate(data):
        if item['question'] in all_questions:
            continue
        all_questions.add(item['question'])
        item['id'] = id
        all_data.append(item)
        id += 1

print(f'total {len(all_data)} data.')
save_to_json(output_json, all_data)
