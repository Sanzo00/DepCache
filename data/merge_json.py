import os
import json


def merge_json_files(directory, output_file):
    merged_data = {}

    for filename in os.listdir(directory):
        if filename.endswith('.json'):
            file_path = os.path.join(directory, filename)
            with open(file_path, 'r', encoding='utf-8') as file:
                try:
                    data = json.load(file)
                    merged_data.update(data)
                except json.JSONDecodeError:
                    print(f"错误: {filename} 不是有效的JSON文件")

    with open(output_file, 'w', encoding='utf-8') as file:
        json.dump(merged_data, file, ensure_ascii=False, indent=2)

    print(f"merged json data save to {output_file}")

    return merged_data


def escape_str(value: str) -> str:
    if not value or len(value) == 0:
        return value

    patterns = {
        '"': " ",
        '{': "",
        '}': "",
    }
    for pattern in patterns:
        if pattern in value:
            value = value.replace(pattern, patterns[pattern])
    if value[0] == " " or value[-1] == " ":
        value = value.strip()
    value = ' '.join(value.split())
    return value


if __name__ == '__main__':

    import argparse

    parser = argparse.ArgumentParser(
        description=
        "Process some entities and triplets for knowledge extraction.")

    parser.add_argument('--data', type=str, default='rgb', help='dataset')

    args = parser.parse_args()

    merged_data = merge_json_files(f'./logs/{args.data}',
                                   f'./triplets/{args.data}_merged.json')

    triplets = []
    for i in range(len(merged_data)):
        # assert f"doc_{i}_extract" in merged_data
        # assert f"doc_{i}_text" in merged_data
        # assert f"doc_{i}_entity" in merged_data
        # assert f"doc_{i}_triplet" in merged_data
        if f'doc_{i}_triplet' not in merged_data or not merged_data[
                f"doc_{i}_triplet"][0]:
            continue

        assert len(merged_data[f"doc_{i}_triplet"]) == 1
        # print(i)
        for triplet in merged_data[f"doc_{i}_triplet"][0]:
            if not isinstance(triplet[0], str):
                print(triplet)

        triplets += [
            triplet for triplet in merged_data[f"doc_{i}_triplet"][0]
            if len(triplet) == 3
        ]

    print(f"got {len(triplets)} triplet")

    filter_triplets = []
    for i, triplet in enumerate(triplets):
        assert isinstance(triplet, list)
        assert len(triplet) == 3, triplet
        triplet = tuple(str(x) for x in triplet)
        triplet = tuple(escape_str(x) for x in triplet)
        triplet = tuple(x.capitalize() for x in triplet)

        if any(elem.lower() in ['', 'null', 'none', "", "unknown"]
               for elem in triplet):
            # if any(elem in [True, False, 'True', 'False'] for elem in triplet):
            # print('filter (null and none) triplet:', triplet)
            continue
        if any(elem.lower().startswith('unknown') for elem in triplet):
            # print(triplet)
            continue
        x, y, z = triplet
        if len(x) >= 256 or len(z) >= 256:
            # print(i, len(x), len(z), triplet)
            continue
            # print([len(x) >= 40 for x in triplet])
        filter_triplets.append(triplet)

    print(f"filter null entity, last {len(filter_triplets)} triplet")

    triplets = list(set(filter_triplets))
    print(f"filter duplicated triplets, last {len(triplets)} triplet")

    l_entities = [x for x, _, _ in triplets]
    r_entities = [x for _, _, x in triplets]
    entities = set(l_entities + r_entities)
    print(f"entities {len(entities)}, triplets {len(triplets)}")

    save_json_path = f'./triplets/{args.data}_triplets.json'
    with open(save_json_path, 'w', encoding='utf-8') as file:
        json.dump(triplets, file, ensure_ascii=False, indent=2)
    print(f"save triplets to {save_json_path}")
