import requests
from wikidata.client import Client

from utils import file_exist, read_json, save_to_json


def load_wikidata5m_triples(file_path):
    """读取 Wikidata5M 数据集中的三元组"""
    triples = []

    with open(file_path, "r") as f:
        for line in f:
            # 假设三元组以 tab 分隔，每一行的格式为 subject, predicate, object
            parts = line.strip().split("\t")
            if len(parts) == 3:
                subject = parts[0]
                predicate = parts[1]
                obj = parts[2]
                triples.append((subject, predicate, obj))
    return triples


def load_entity_mapping(file_path):
    """加载 Wikidata5M 的实体映射文件，返回 Q编号 -> 名称 的字典"""
    entity_map = {}
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            # if len(parts) == 2:
            entity_id = parts[0]
            entity_name = parts[1]
            entity_map[entity_id] = entity_name
    return entity_map


# # 加载本地实体文件
# entity_file = '/home/hdd/dataset/kg-data/Wikidata5M/wikidata/wikidata5m_entity.txt'  # 替换为下载的 wikidata5m_entity.txt 文件
# entity_map = load_entity_mapping(entity_file)

# # 示例：获取某些实体的名称
# sample_qids = ['Q42', 'Q5', 'Q326660', 'Q22686']
# for qid in sample_qids:
#     print(f"{qid} -> {entity_map.get(qid, qid)}")

# 初始化客户端
client = Client()
sample_qids = ["Q29387131", "P31", "Q5", "Q326660", "P1412", "Q652"]

# 获取实体 Q42 (Douglas Adams)
# for id in sample_qids:
#     # entity = client.get(id, load=True)
#     entity = client.get(id, load=False)
#     label = entity.label
#     description = entity.description
#     print(id)
#     print(f"entity: {entity}")
#     print(f"label: {label}")
#     print(f"desc: {description}")
#     print()


def load_ids(entity_ids_file):
    """加载 all_entity_ids.del 文件并构建 id -> Q编号 的映射"""
    id_to_qid = {}
    with open(entity_ids_file, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            assert len(parts) == 2
            entity_id = parts[0]
            qid = parts[1]
            id_to_qid[entity_id] = qid
    return id_to_qid


def load_mentions(entity_mentions_file):
    """加载 entity_mentions.del 文件并构建 id -> 名字 的映射"""
    id_to_name = {}
    with open(entity_mentions_file, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            assert len(parts) == 2
            entity_id = parts[0]
            name = parts[1]
            id_to_name[entity_id] = name
    return id_to_name


def get_wikidata_labels(identifiers):
    """通过 Wikidata API 获取实体的标签（名字）"""
    url = "https://www.wikidata.org/w/api.php"

    # 请求参数
    params = {
        "action": "wbgetentities",
        "ids": "|".join(identifiers),  # 传入的 Q 编号，使用 '|' 分隔
        "format": "json",
        "props": "labels",
        "languages": "en",  # 获取英文标签
    }

    response = requests.get(url, params=params)

    if response.status_code == 200:
        data = response.json()
        labels = {}
        # print(data)
        # print()
        # print(data.keys())
        # print()
        for entity_id, entity_data in data["entities"].items():
            if "labels" in entity_data and "en" in entity_data["labels"]:
                labels[entity_id] = entity_data["labels"]["en"]["value"]
            else:
                labels[entity_id] = entity_id  # 如果没有找到标签，就返回原始 ID
        return labels
    else:
        raise Exception(
            f"Error fetching data from Wikidata API: {response.status_code}"
        )


def get_wikidata5m_entity_name():
    entity_ids_file = "/home/hdd/dataset/kg-data/wikidata5m-si/all_entity_ids.del"
    entity_mentions_file = "/home/hdd/dataset/kg-data/wikidata5m-si/entity_mentions.del"

    id_to_qid = load_ids(entity_ids_file)
    id_to_name = load_mentions(entity_mentions_file)

    entity_path = "./wikidata5m_entity.del"

    if file_exist(entity_path) and False:
        qid_to_name = read_json(entity_path)
    else:
        qid_to_name = read_json(entity_path)
        # qid_to_name = {}
        unkonw_qid = set()
        for id, qid in id_to_qid.items():
            if id not in id_to_name:
                unkonw_qid.add(qid)
            else:
                if qid in qid_to_name:
                    assert id_to_name[id] == qid_to_name[qid]
                qid_to_name[qid] = id_to_name[id]

        save_to_json(entity_path, qid_to_name)

        # 示例 Q 编号

        unique_ids = []
        for qid in unkonw_qid:
            if qid not in qid_to_name:
                unique_ids.append(qid)

        # identifiers = ['Q42', 'Q5', 'Q326660']

        for i in range(0, len(unique_ids), 10):
            labels = get_wikidata_labels(unique_ids[i : i + 10])
            for qid, label in labels.items():
                # print(f"{qid} -> {label}")
                print(qid, label)
                qid_to_name[qid] = label
            save_to_json(entity_path, qid_to_name)

        # for qid in unkonw_qid:
        #     if qid in qid_to_name:
        #         continue
        #     entity = client.get(qid, load=False)
        #     print(type(entity.label))
        #     label = str(entity.label)
        #     print(type(label))
        #     qid_to_name[qid] = label
        #     print(qid, label)
        #     save_to_json(entity_path, qid_to_name)


def get_wikidata5m_rel_name():
    rel_ids_file = "/home/hdd/dataset/kg-data/wikidata5m-si/relation_ids.del"
    rel_mentions_file = "/home/hdd/dataset/kg-data/wikidata5m-si/relation_mentions.del"

    id_to_qid = load_ids(rel_ids_file)
    id_to_name = load_mentions(rel_mentions_file)

    rel_path = "./wikidata5m_rel.del"

    if file_exist(rel_path):
        qid_to_name = read_json(rel_path)
    else:
        qid_to_name = {}
        unkonw_qid = set()
        for id, qid in id_to_qid.items():
            if id not in id_to_name:
                unkonw_qid.add(qid)
            else:
                if qid in qid_to_name:
                    assert id_to_name[id] == qid_to_name[qid]
                qid_to_name[qid] = id_to_name[id]

        save_to_json(rel_path, qid_to_name)

        client = Client()
        for qid in unkonw_qid:
            entity = client.get(qid, load=True)
            qid_to_name[qid] = entity.label
            print(qid, entity.label)
        save_to_json(rel_path, qid_to_name)


def wikidata5m_triplet():

    entity_path = "./wikidata5m_entity.del"
    rel_path = "./wikidata5m_rel.del"

    qid_to_name = read_json(entity_path)
    pid_to_name = read_json(rel_path)

    entity_ids_file = (
        "/home/hdd/dataset/kg-data/Wikidata5M/wikidata/wikidata5m_all_triplet.txt"
    )

    triplets = load_wikidata5m_triples(entity_ids_file)

    l_ent = [s for s, _, _ in triplets]
    r_ent = [s for _, _, s in triplets]
    ent = set(l_ent + r_ent)

    exit_ent = set(qid_to_name.keys())

    last = list(ent - exit_ent)
    print("existing entity", len(exit_ent))
    print("all entity", len(ent))
    print("unknow entity:", len(last))

    # exit(0)

    step = 50
    for i in range(0, len(last), step):
        labels = get_wikidata_labels(last[i : i + step])
        for qid, label in labels.items():
            # print(f"{qid} -> {label}")
            print(qid, label)
            if qid == label:
                continue
            qid_to_name[qid] = label
        save_to_json(entity_path, qid_to_name)
        print()

    exit(0)

    # triples_rename = [(qid_to_name[s], pid_to_name[p], qid_to_name[o]) for s,p,o in triplets]

    triples_rename = []

    for s, p, o in triplets:
        s = qid_to_name.get(s, s)
        p = pid_to_name.get(p, p)
        o = qid_to_name.get(o, o)
        triples_rename.append((s, p, o))

    save_to_json("./wikidata5m_triplets.json", triples_rename)


# entity = client.get('Q2159247', load=True)
# print(entity)
# print(entity.label)

# get_wikidata5m_entity_name()
# get_wikidata5m_rel_name()
wikidata5m_triplet()

exit()

# qid_to_name = {qid:id_to_name.get(id, qid) for id,qid in id_to_qid.items()}

entity_path = "./wikidata5m_entity.del"
rel_path = "./wikidata5m_rel.del"

qid_to_name = read_json(entity_path)
pid_to_name = read_json(rel_path)

sample_qids = ["Q29387131", "P31", "Q5", "Q326660", "P1412", "Q652"]

# 获取实体 Q42 (Douglas Adams)
for id in sample_qids:

    if id[0] == "Q":
        name = qid_to_name[id]
    else:
        name = pid_to_name[id]
    print(id)
    print(f"name: {name}")

file_path = "/home/hdd/dataset/kg-data/kge-dataset/wikidata5m"
file_path = f"{file_path}/train.txt"
triples = load_wikidata5m_triples(file_path)

entity_ids = [u for u, _, _ in triples]
entity_ids += [v for _, _, v in triples]
rel_ids = [r for _, r, _ in triples]
entity_ids = list(set(entity_ids))
rel_ids = list(set(rel_ids))

print(f"entities: {len(entity_ids)}, rel: {len(rel_ids)}")

# # 打印前10个三元组
# for i, triple in enumerate(triples[:10]):
#     print(f"Triple {i+1}: 主语: {triple[0]}, 谓语: {triple[1]}, 宾语: {triple[2]}")
