import os
from typing import Any, Dict, List, Optional, Tuple

import redis
from falkordb import FalkorDB
from llama_index.core import (
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.retrievers import KnowledgeGraphRAGRetriever
from llama_index.graph_stores.falkordb import FalkorDBGraphStore


class Falkor:

    def __init__(
        self,
        space_name,
        timeout=1000000,
        server_ip="127.0.0.1",
        server_port="6379",
        create=False,
        verbose=False,
    ):
        self.timeout = timeout
        self.server_ip = server_ip
        self.server_port = server_port
        self.space_name = space_name
        self.verbose = verbose
        self.store: FalkorDBGraphStore = None

        db = FalkorDB(host=self.server_ip, port=self.server_port)
        db.config_set("RESULTSET_SIZE", 100000)  # 设置查询结果大小

        self.graph = db.select_graph(space_name)
        self.info()

        try:
            self.store, self.storage_context = self.init_falkor_store()
        except Exception:
            print(
                f"please use NebulaClient().create() to create space {self.space_name}!!!\n\n\n"
            )
        self.graph_schema = self.store.get_schema(refresh=None)
        self.retriever = None
        self.entities = self.get_all_entities()

    def init_falkor_store(self):
        graph_store = FalkorDBGraphStore(
            "redis://localhost:6379",
            database=self.space_name,
            decode_responses=True,
        )
        storage_context = StorageContext.from_defaults(graph_store=graph_store)
        return graph_store, storage_context

    def info(self):
        print(f"图空间名称: {self.space_name}")

        try:
            entity_result = self.graph.ro_query(
                "MATCH (n) RETURN count(n)", timeout=self.timeout
            )
            entity_count = entity_result.result_set[0][0]
            print(f"图中有 {entity_count} 个节点")

            edge_result = self.graph.ro_query(
                "MATCH ()-[r]->() RETURN count(r)", timeout=self.timeout
            )
            edge_count = edge_result.result_set[0][0]
            print(f"图中有 {edge_count} 条边")
        except redis.exceptions.ResponseError as e:
            # 如果是图为空的特定报错，跳过
            if "Invalid graph operation on empty key" in str(e):
                print("图为空，跳过节点/边统计")
            else:
                # 其他类型的错误继续抛出，便于排查
                raise e

    def upsert_triplet(self, triplet: Tuple[str, str, str]):
        self.store.upsert_triplet(*triplet)

    def delete_graph(self):
        self.graph.delete()
        print(f"图 {self.space_name} 已删除")

    def get_storage_context(self):
        return self.storage_context

    def get_space_name(self):
        return self.space_name

    def get_index(self):
        return load_index_from_storage(self.storage_context)

    def get_rel_map(self, entities, depth=2, limit=30):

        rel_map: Dict[str, List[List[str]]] = {}
        if entities is None or len(entities) == 0:
            # unlike simple graph_store, we don't do get_all here
            return rel_map

        query = f"""
            MATCH (n1:{"Entity"})
            WHERE n1.id IN $subjs
            WITH n1
            MATCH p=(n1)-[e*1..{depth}]-(z)
            RETURN p LIMIT {limit}
        """

        data = self.graph.query(query, params={"subjs": entities}, timeout=self.timeout)
        results = data.result_set
        if not results:
            return rel_map

        for record in results:
            nodes = record[0].nodes()
            edges = record[0].edges()

            subj_id = nodes[0].properties["id"]
            path = [subj_id]
            for i, edge in enumerate(edges):
                dest = nodes[i + 1]
                dest_id = dest.properties["id"]
                path.append(edge.relation)
                path.append(dest_id)

            paths = rel_map[subj_id] if subj_id in rel_map else []
            paths.append(path)
            rel_map[subj_id] = paths

        return rel_map

    def set_retriever(self, llm_env, limit=30):
        self.retriever = KnowledgeGraphRAGRetriever(
            storage_context=self.storage_context,
            graph_traversal_depth=2,
            retriever_mode="keyword",
            verbose=False,
            entity_extract_template=llm_env.keyword_extract_prompt_template,
            synonym_expand_template=llm_env.synonym_expand_prompt_template,
            # clean_kg_sequences_fn=self.clean_kg_sequences,
            max_knowledge_sequence=limit,
        )

    def get_entities(self, query_str: str) -> List[str]:
        """Get entities from query string."""
        return self.retriever._get_entities(query_str)

    def _get_knowledge_sequence(
        self, entities: List[str]
    ) -> Tuple[List[str], Optional[Dict[Any, Any]]]:
        return self.retriever._get_knowledge_sequence(entities)

    def get_knowledge_sequence(self, rel_map):
        knowledge_sequence = []
        if rel_map:
            for paths in rel_map.values():
                for path in paths:
                    # 将列表用逗号连接成字符串，并在末尾加换行符
                    line = ",  ".join(path) + "\n"
                    knowledge_sequence.append(line)
        else:
            print("> No knowledge sequence extracted from entities.")
            return []
        return knowledge_sequence

    def get_all_entities(self):
        from utils import file_exist, read_json, save_to_json

        base_dir = os.path.expanduser("~")
        triplet_dir = os.path.join(base_dir, "DepCache/data/triplets")
        entities_file = os.path.join(triplet_dir, f"{self.space_name}_entities.json")

        if file_exist(entities_file):
            print(f"load entities from {entities_file}")
            entities = read_json(entities_file)
        else:
            triplets_file = os.path.join(
                triplet_dir, f"{self.space_name}_triplets.json"
            )

            if file_exist(triplets_file):
                all_triplets = read_json(triplets_file)
            else:
                all_triplets = self.get_triplets()
            left_entities = [triplet[0] for triplet in all_triplets]
            right_entities = [triplet[2] for triplet in all_triplets]
            entities = sorted(list(set(left_entities + right_entities)))

            # assert len(entities - entities1) == 0 and len(entities1 - entities) == 0
            save_to_json(entities_file, entities)

            # print(f'triplets: {len(all_triplets)}, entities: {len(entities)}')
        print(f"entities: {len(entities)}")

        return set(entities)

    def get_triplets(self):
        triplets = []

        # 直接查询所有三元组，不使用 SKIP 和 LIMIT
        query = "MATCH (s)-[r]->(t) RETURN s, type(r), t"
        result = self.graph.query(query, timeout=self.timeout)

        for record in result.result_set:
            subject = record[0].properties.get("id", str(record[0]))
            relationship = record[1]
            target = record[2].properties.get("id", str(record[2]))

            triplets.append([subject, relationship, target])

        if self.verbose:
            print(f"从图 {self.space_name} 中检索到 {len(triplets)} 个三元组")

        return triplets


if __name__ == "__main__":

    space_name = "dragonball"
    db = Falkor(space_name)
    rel_map = db.get_rel_map(
        ["The admission records for y. evans", "Medical orders for y. evans"],
        depth=2,
        limit=30,
    )
    print(f"len(rel_map): {len(rel_map)}")
    print(f"rel_map: {rel_map}")

    knowledge_sequences = []
    for k, v in rel_map.items():
        # print(k, type(v))
        kg_seqs = db.get_knowledge_sequence({k: v})
        knowledge_sequences.append(kg_seqs)
    print(f"knowledge_sequences: {len(knowledge_sequences)}")
    print(f"knowledge_sequences: {knowledge_sequences}")

    # 删除图
    # space_name = "multihop"
    # db = Falkor(space_name)
    # db.delete_graph()
