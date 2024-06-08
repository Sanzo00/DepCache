from llama_index.graph_stores.neo4j import Neo4jGraphStore
from llama_index.vector_stores.neo4jvector import Neo4jVectorStore
import time
import re
from typing import Any, Dict, List, Optional, Tuple
from llama_index.core.schema import (
    # BaseNode,
    # MetadataMode,
    NodeWithScore,
    QueryBundle,
    TextNode,
)
from llama_index.core import (
    # Document,
    Settings,
    KnowledgeGraphIndex,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.ingestion import run_transformations

# from llama_index.core.vector_stores.types import (
#     MetadataFilters,
#     VectorStoreQuery,
#     VectorStoreQueryMode,
#     VectorStoreQueryResult,
# )
from llama_index.readers.wikipedia import WikipediaReader


class MyNeo4jGraphStore(Neo4jGraphStore):

    def __init__(
        self,
        username: str,
        password: str,
        url: str,
        database: str = "neo4j",
        node_label: str = "Entity",
        edge_label: str = "Relation",
        **kwargs: Any,
    ) -> None:
        super().__init__(username=username,
                         password=password,
                         url=url,
                         database=database,
                         node_label=node_label,
                         kwargs=kwargs)
        self.edge_label = edge_label

    def get(self, subj: str) -> List[List[str]]:
        """Get triplets."""
        query = """
            MATCH (n1:%s)-[r]->(n2:%s)
            WHERE n1.id = $subj
            RETURN r.id, n2.id;
        """
        # RETURN type(r), n2.id;

        prepared_statement = query % (self.node_label, self.node_label)

        with self._driver.session(database=self._database) as session:
            data = session.run(prepared_statement, {"subj": subj})
            return [record.values() for record in data]

    def get_rel_map(self,
                    subjs: Optional[List[str]] = None,
                    depth: int = 2,
                    limit: int = 30) -> Dict[str, List[List[str]]]:
        """Get flat rel map."""
        # The flat means for multi-hop relation path, we could get
        # knowledge like: subj -> rel -> obj -> rel -> obj -> rel -> obj.
        # This type of knowledge is useful for some tasks.
        # +-------------+------------------------------------+
        # | subj        | flattened_rels                     |
        # +-------------+------------------------------------+
        # | "player101" | [95, "player125", 2002, "team204"] |
        # | "player100" | [1997, "team204"]                  |
        # ...
        # +-------------+------------------------------------+

        # print('My own neo4j graph database!!!!!1')
        rel_map: Dict[Any, List[Any]] = {}
        if subjs is None or len(subjs) == 0:
            # unlike simple graph_store, we don't do get_all here
            return rel_map

        query = (
            f"""MATCH p=(n1:{self.node_label})-[r:{self.edge_label}*1..{depth}]->() """
            f"""WHERE toLower(n1.id) IN {[subj.lower() for subj in subjs] if subjs else []}"""
            "UNWIND relationships(p) AS rel "
            "WITH n1.id AS subj, p, apoc.coll.flatten(apoc.coll.toSet("
            "collect([rel.id, endNode(rel).id]))) AS flattened_rels "
            f"RETURN subj, collect(flattened_rels) AS flattened_rels LIMIT {limit}"
        )

        data = list(self.query(query, {"subjs": subjs}))
        if not data:
            return rel_map

        for record in data:
            rel_map[record["subj"]] = record["flattened_rels"]
        return rel_map

    def escape_str(self, value: str) -> str:
        """Escape String for NebulaGraph Query."""
        patterns = {
            '"': " ",
        }
        for pattern in patterns:
            if pattern in value:
                value = value.replace(pattern, patterns[pattern])
        if value[0] == " " or value[-1] == " ":
            value = value.strip()

        value = re.sub(r'\s+', ' ', value)

        return value

    def upsert_triplet(self, subj: str, rel: str, obj: str) -> None:

        subj = self.escape_str(subj).capitalize()
        rel = self.escape_str(rel).capitalize()
        obj = self.escape_str(obj).capitalize()

        # entities = [entity.capitalize() for entity in entities]

        # print('My own neo4j graph database!!!!!1')
        """Add triplet."""
        query = """
            MERGE (n1:`%s` {id:$subj})
            MERGE (n2:`%s` {id:$obj})
            MERGE (n1)-[r:`%s` {id:$rel}]->(n2)
        """

        prepared_statement = query % (
            self.node_label,
            self.node_label,
            self.edge_label,
        )

        with self._driver.session(database=self._database) as session:
            rel = rel.replace(" ", "_").upper()
            session.run(prepared_statement, {
                "subj": subj,
                "obj": obj,
                "rel": rel
            })


class Neo4jVectorDB:

    def __init__(self,
                 embed_dim,
                 username='neo4j',
                 password='12345678',
                 ip='bolt://localhost',
                 port=7689):
        # self.username = username
        # self.password = password
        # self.username = username
        # self.database=database
        self.url = f'{ip}:{port}'
        self.store = Neo4jVectorStore(username, password, self.url, embed_dim)
        self.index = VectorStoreIndex.from_vector_store(self.store)
        # print('index', self.index, self.index.index_struct)
        self.retriever = self.index.as_retriever()

        self.storage_context = StorageContext.from_defaults(
            vector_store=self.store)

    def get_vector_store_index(self):
        return self.index

    def query(self, query):
        ret = self.store.database_query(query)
        self.print_resp(ret)
        return ret

    def count(self):
        # ret =
        self.query('match(n) return count(n)')
        # print(ret)
        # self.print_resp(ret)
        # return ret

    def show_index(self):
        self.query('show indexes where type = "VECTOR"')

    def print_resp(self, results):
        for record in results:
            # print("Record:")
            print("\n#####################")
            for key, value in record.items():
                print(f"{key}: {value}")
            print("#####################\n")

    def dims(self):
        print("#####################")
        print('dims:', self.store.embedding_dimension)
        print("#####################")

    def clear(self):
        self.query('match(n) detach delete n')

    def insert_documents(self, docs):
        nodes = run_transformations(
            docs,  # type: ignore
            Settings.transformations,
            show_progress=True,
        )
        self.insert_nodes(nodes)

        # self.index.from_documents(docs, self.storage_context)

    def insert_nodes(self, nodes):
        self.index._add_nodes_to_index(index_struct=self.index.index_struct,
                                       nodes=nodes,
                                       show_progress=True)

    def retrieve_nodes(self, query, embedding) -> List[NodeWithScore]:
        query_bundle = QueryBundle(query_str=query, embedding=embedding)
        print(query_bundle.query_str)
        # query_bundle.query_str = query
        # query_bundle.embedding = embedding
        nodes = self.retriever._retrieve(query_bundle=query_bundle)
        return nodes


class Neo4jGraphDB:

    def __init__(self,
                 username='neo4j',
                 password='12345678',
                 ip='bolt://localhost',
                 port=7688):
        # self.username = username
        # self.password = password
        # self.username = username
        # self.database=database
        self.url = f'{ip}:{port}'

        # self.store = Neo4jGraphStore(username, password, self.url)
        self.store = MyNeo4jGraphStore(username, password, self.url)
        # self.index = KnowledgeGraphIndex.from_vector_store(self.store)
        # print('index', self.index, self.index.index_struct)

        self.storage_context = StorageContext.from_defaults(
            graph_store=self.store)

    def info(self):
        self.num_nodes()
        self.num_edges()
        self.node_labels()
        self.edge_labels()

    def get_vector_store_index(self):
        return self.index

    def query(self, query, info=True):
        ret = self.store.query(query)
        if info:
            self.print_resp(ret)
        return ret

    def show_index(self):
        self.query('show indexes where type = "VECTOR"')

    def node_labels(self):
        self.query(
            'MATCH (n) RETURN DISTINCT labels(n) AS node_labels, COUNT(*) AS count'
        )

    def edge_labels(self):
        self.query(
            'MATCH ()-[r]->() RETURN DISTINCT type(r) AS relationshipType, COUNT(*) AS count'
        )

    def num_nodes(self):
        self.query('MATCH (n) RETURN COUNT(n) AS num_nodes')

    def num_edges(self):
        self.query('MATCH ()-[r]->() RETURN COUNT(r) AS num_edges')

    def edges(self, limit=10):
        query = f"""
            MATCH (n1)-[r]->(n2)
            RETURN n1.id AS source, r.id AS relationship, n2.id AS target limit {limit}
        """
        result = self.query(query, info=False)

        edges = []
        for record in result:
            edges.append(
                (record["source"], record["relationship"], record["target"]))
            print(edges[-1])
        return edges

    def print_resp(self, results):
        for record in results:
            # print("Record:")
            print("\n#####################")
            for key, value in record.items():
                print(f"{key}: {value}")
            print("#####################\n")

    def dims(self):
        print("#####################")
        print('dims:', self.store.embedding_dimension)
        print("#####################")

    def clear(self):
        # ret =
        # clearn nodes and edges
        self.query('match(n) detach delete n')
        # self.query('match(n) with n limit 100000 detach delete n')
        # self.query(f"""
        # MATCH (n)
        # WITH n LIMIT 10000
        # DETACH DELETE n
        # RETURN count(n) as deleted_count
        # """)
        self.query("MATCH ()-[r]->() DELETE r")
        # self.query("MATCH ()-[r]->() with n limit 100000 DELETE r")
        return

        # clear edge relation type
        self.query("CALL apoc.schema.assert({}, {}) YIELD label, key")

        # clear node labels
        self.query("""
        CALL db.labels() YIELD label
        WITH label WHERE label IS NOT NULL
        CALL apoc.schema.assert({[label]: []}, {}) YIELD label, key
        RETURN label, key
        """)

    # def clear_database(self):
    #     # 删除所有节点和关系
    #     self.query("MATCH (n) DETACH DELETE n")

    #     self.query(
    #         "MATCH ()-[r]->() DELETE r"
    #     )
    #     return

    #     # 删除所有约束
    #     constraints = self.query("SHOW CONSTRAINTS")
    #     for constraint in constraints:
    #         print(constraint)
    #         if 'name' in constraint.keys():
    #             self.query(f"DROP CONSTRAINT {constraint['name']}")

    #     # 删除所有索引
    #     indexes = self.query("SHOW INDEXES")
    #     for index in indexes:
    #         if 'name' in index.keys():
    #             self.query(f"DROP INDEX {index['name']}")
    #             try:
    #                 self.query(f"DROP INDEX {index['name']}")
    #             except Exception as e:
    #                 print(f"Error dropping index {index['name']}: {e}")

    #     # 删除所有关系类型（如果可以）
    #     relationship_types = self.query("CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType")
    #     for rt in relationship_types:
    #         try:
    #             self.query(f"DROP RELATIONSHIP TYPE {rt['relationshipType']}")
    #         except Exception as e:
    #             print(f"Error dropping relationship type {rt['relationshipType']}: {e}")

    #     print("Database has been cleared.")

    def insert_documents(self, docs):
        nodes = run_transformations(
            docs,  # type: ignore
            Settings.transformations,
            show_progress=True,
        )
        self.insert_nodes(nodes)

        # self.index.from_documents(docs, self.storage_context)

    def insert_nodes(self, nodes):
        self.index._add_nodes_to_index(index_struct=self.index.index_struct,
                                       nodes=nodes,
                                       show_progress=True)

    def set_retriever(self, llm_env, limit=10):
        pass

    def get_rel_map(self, entities, depth=2, limit=30):
        ret = self.store.get_rel_map(entities, depth=depth, limit=limit)
        # print(ret)
        return ret

    def clean_rel_map(self, rel_map):
        return rel_map

    def get_knowledge_sequence(self, clean_rel_map):
        all_knowledge_seq = []
        for ent, rels in clean_rel_map.items():
            for rel in rels:
                n_rel = len(rel)
                assert n_rel % 2 == 0
                output = f'{ent} ' + ' '.join(
                    [f'-{rel[i]}-> {rel[i+1]}' for i in range(0, n_rel, 2)])
                # print(output)
                all_knowledge_seq.append(output)

        return all_knowledge_seq

    def _build_nodes(self,
                     knowledge_sequence: List[str],
                     rel_map: Optional[Dict[Any, Any]] = None,
                     graph_traversal_depth=2) -> List[NodeWithScore]:
        if len(knowledge_sequence) == 0:
            return []

        _new_line_char = "\n"
        context_string = (
            f"The following are knowledge sequence in max depth"
            f" {graph_traversal_depth} "
            f"in the form of directed graph like:\n"
            f"`subject -[predicate]->, object, <-[predicate_next_hop]-,"
            f" object_next_hop ...`"
            f" extracted based on key entities as subject:\n"
            f"{_new_line_char.join(knowledge_sequence)}")

        rel_node_info = {
            "kg_rel_map": rel_map,
            "kg_rel_text": knowledge_sequence,
        }
        metadata_keys = ["kg_rel_map", "kg_rel_text"]

        # if self._graph_schema != "":
        #     rel_node_info["kg_schema"] = {"schema": self._graph_schema}
        #     metadata_keys.append("kg_schema")
        node = NodeWithScore(node=TextNode(
            text=context_string,
            score=1.0,
            metadata=rel_node_info,
            excluded_embed_metadata_keys=metadata_keys,
            excluded_llm_metadata_keys=metadata_keys,
        ))
        return [node]

    def upsert_triplet(self, triplet: Tuple[str, str, str]):
        self.store.upsert_triplet(*triplet)


def get_wiki_docs(wiki_pages, verbose=False):
    loader = WikipediaReader()
    wiki_documents = loader.load_data(pages=wiki_pages, auto_suggest=False)
    text_length = [len(wiki.text) for wiki in wiki_documents]
    text_ids = [wiki.id_ for wiki in wiki_documents]
    doc_ids = [wiki.doc_id for wiki in wiki_documents]
    if verbose:
        print(
            f'Loaded {len(wiki_documents)} documents, text ids: {text_ids}, doc ids: {doc_ids}, text length: {text_length}, tot text: {sum(text_length)}'
        )
    return wiki_documents


def test_insert_triplets(neo4j_graph_db, n_triplets):
    time_cost = -time.time()
    for i in range(n_triplets):
        x = i
        y = i + n_triplets
        z = i + n_triplets + n_triplets
        neo4j_graph_db.db.upsert_triplet(str(x), str(y), str(z))
        # print(f'inset {i}: {x}, {y}, {z}')
        if i % 10000 == 0:
            time_cost += time.time()

            print(f'inset {i}: {x}, {y}, {z}, time_cost {time_cost:.3f}')
            neo4j_graph_db.num_nodes()
            neo4j_graph_db.num_edges()
            time_cost = -time.time()


def test_vector_query():
    neo4j_vector_db = Neo4jVectorDB(embed_dim=1024)
    neo4j_vector_db.count()
    neo4j_vector_db.dims()
    neo4j_vector_db.show_index()
    # neo4j_vector_db.clear()
    neo4j_vector_db.count()

    # wiki_pages = ["Lebron James", "Justin Bieber"]
    # docs = get_wiki_docs(wiki_pages)
    # neo4j_vector_db.insert_documents(docs)

    index = neo4j_vector_db.get_vector_store_index()
    query_engine = index.as_query_engine()
    response = query_engine.query("Tell me about Lebron James?")
    print(response)

    response = query_engine.query("Tell me about Justin Bieber?")
    print(response)


def test_graph_query():
    neo4j_graph_db = Neo4jGraphDB()
    neo4j_graph_db.num_nodes()
    neo4j_graph_db.num_edges()
    neo4j_graph_db.node_labels()
    neo4j_graph_db.edge_labels()
    neo4j_graph_db.edges(limit=5)
    # neo4j_graph_db.clear()
    # neo4j_graph_db.clear_database()

    # import time
    # time_start = -time.time()
    # ret = neo4j_graph_db.db.get_rel_map(['Philz'])
    # time_start += time.time()
    # print('time cost', time_start)
    # print(ret)

    # exit(0)

    # test_insert_triplets(neo4j_graph_db, 10000000)
    ret = neo4j_graph_db.db.upsert_triplet('Philz', 'love', 'sanzo')
    ret = neo4j_graph_db.db.upsert_triplet('Sanzo', 'love', 'xxx yy ')
    ret = neo4j_graph_db.db.upsert_triplet('philz', 'love', 'Sanzo')
    ret = neo4j_graph_db.db.upsert_triplet('Yang', 'at', ' phiLz ')

    ret = neo4j_graph_db.db.get_rel_map(['Philz'])
    print(ret)

    ret = neo4j_graph_db.db.get_rel_map(['yang'])
    print(ret)

    # wiki_pages = ["Lebron James", "Justin Bieber"]
    wiki_pages = ["Hello"]
    docs = get_wiki_docs(wiki_pages)
    # neo4j_graph_db.insert_documents(docs)

    index = KnowledgeGraphIndex.from_documents(
        docs,
        storage_context=neo4j_graph_db.storage_context,
        max_triplets_per_chunk=2,
    )

    query_engine = index.as_query_engine(
        include_text=True,
        response_mode="tree_summarize",
        embedding_mode="hybrid",
        similarity_top_k=5,
    )
    # "Tell me more about what the author worked on at Interleaf"

    response = query_engine.query("Tell me more about Philz")
    print(response)


if __name__ == '__main__':
    from utils.llm_env import OllamaEnv
    OllamaEnv(llm_mode_name='llama2:7b',
              timeout=200,
              port=11435,
              embed_batch_size=1)

    test_vector_query()
    # test_graph_query()
