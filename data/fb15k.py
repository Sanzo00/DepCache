def load_entity_mapping(entity_file):
    """读取实体文件并构建 mid 到 实体名称 的映射"""
    entity_map = {}
    with open(entity_file, 'r') as f:
        for line in f:
            # 处理每一行
            parts = line.strip().split('\t')
            if len(parts) == 2:
                mid = parts[0]  # 第一个是实体的 mid
                # name = parts[1].strip("'")  # 第二个是实体的名字，去除引号
                name = parts[1]
                # if '"' in name:
                #     print(name, name.replace('"', ''))
                name.replace('"', '')

                entity_map[mid] = name
    return entity_map


def extract_triples(file_path, entity_map):
    triples = []

    unkonw_entity = set()

    # 打开文件并逐行读取
    with open(file_path, 'r') as f:
        for line in f:
            # 假设文件中每行是 tab 分隔的 subject, predicate, object
            parts = line.strip().split('\t')
            if len(parts) == 3:
                subject = parts[0]  # 第一个元素是主语
                predicate = parts[1]  # 第二个元素是谓语
                obj = parts[2]  # 第三个元素是宾语

                if subject not in entity_map:
                    unkonw_entity.add(subject)
                if obj not in entity_map:
                    unkonw_entity.add(obj)

                subject = entity_map.get(subject, subject)
                obj = entity_map.get(obj, obj)

                simplified_predicate = predicate.split('/')[-1]

                # if subject.lower() == 'Elon Musk'.lower():
                #   print(subject, predicate, obj)

                triples.append((subject, simplified_predicate, obj))
            else:
                print(f"Skipping malformed line: {line.strip()}")  # 处理错误行

    print(f"unknown entity: {len(unkonw_entity)}")
    return triples


def parse_triplet(file_path):
    entity_file = f'{file_path}/entity_strings.del'
    entity_map = load_entity_mapping(entity_file)

    file_path = f'{file_path}/train.txt'
    triples = extract_triples(file_path, entity_map)

    #   for i, triple in enumerate(triples[:10]):  # 打印前10个三元组
    #       print(f"Triple {i+1}: ({triple[0]}, {triple[1]}, {triple[2]})")

    print(f"entity_map: {len(entity_map)}")
    print(f"triples: {len(triples)}")

    return triples


if __name__ == '__main__':

    from utils import save_to_json
    json_path = '/home/yuanh/rag-cache/data/triplets'

    fb15k_237_path = '/home/hdd/dataset/kg-data/kge-dataset/fb15k-237'
    fb15k_237_triplets = parse_triplet(fb15k_237_path)
    fb15k_237_triplets = list(
        set([tuple(triplet) for triplet in fb15k_237_triplets]))
    save_to_json(f'{json_path}/fb15k_237_triplets.json', fb15k_237_triplets)

    fb15k_path = '/home/hdd/dataset/kg-data/kge-dataset/fb15k'
    fb15k_triplets = parse_triplet(fb15k_path)
    fb15k_triplets = list(set([tuple(triplet) for triplet in fb15k_triplets]))
    save_to_json(f'{json_path}/fb15k_triplets.json', fb15k_triplets)
