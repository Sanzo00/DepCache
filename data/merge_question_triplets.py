from utils import read_json, save_to_json

input_json = [
    'tq_triplets0-2000.json',
    'tq_triplets2000-2050.json',
    'tq_triplets2050-2200.json',
    'tq_triplets2200-2500.json',
    'tq_triplets2500-3000.json',
    'tq_triplets3000-3500.json',
    'tq_triplets3500-4000.json',
    'tq_triplets4000-4500.json',
    'tq_triplets4500-5000.json',
    'tq_triplets5000-5200.json',
    'tq_triplets5200-5400.json',
    'tq_triplets5400-5600.json',
    'tq_triplets5600-5800.json',
    'tq_triplets5800-6000.json',
]

output_json = 'tq_triplets0-6000.json'

all_data = {}

for file in input_json:
    data = read_json(file)
    print(f'read {len(data)} from {file}')
    all_data.update(data)

print(f'total {len(all_data)} data.')

save_to_json(output_json, all_data)
