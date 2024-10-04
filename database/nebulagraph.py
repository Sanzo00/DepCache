import os
# from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from typing import Any, Dict, List, Optional, Tuple
from llama_index.core import StorageContext
from llama_index.core import KnowledgeGraphIndex
# from llama_index.core.graph_stores.nebula import NebulaGraphStore
from llama_index.legacy.graph_stores.nebulagraph import NebulaGraphStore

# from nebula3.common.ttypes import ErrorCode
# from nebula3.gclient.net import Connection
# from nebula3.gclient.net.SessionPool import SessionPool
# from nebula3.Config import SessionPoolConfig
from nebula3.gclient.net import ConnectionPool
from nebula3.Config import Config
# from nebula3.common import *
import json
from utils.base import file_exist
from utils.llm_env import EmbeddingEnv
import numpy as np

# import sys
# sys.path.append('.')
# sys.path.append('..')

from database.FormatResp import print_resp
import time
# from database.utils import *

# from utils.openai_env import service_context
from llama_index.core import load_index_from_storage
from llama_index.core.utils import print_text
import re
# from utils.utils import create_dir
from llama_index.core.schema import (
    # BaseNode,
    # MetadataMode,
    NodeWithScore,
    # QueryBundle,
    TextNode,
)

from llama_index.core.retrievers import (
    KnowledgeGraphRAGRetriever, )

from utils.extract_subgraph import filter_pr_rels
from utils.pruning import semantic_pruning, semantic_pruning_triplets

fmt = "\n=== {:30} ===\n"


class NebulaClient:

    def __init__(self):
        config = Config()
        config.max_connection_pool_size = 10

        self.connection_pool = ConnectionPool()
        ok = self.connection_pool.init([('127.0.0.1', 9669)], config)
        assert ok

        self.session = self.connection_pool.get_session('root', 'nebula')

    def __del__(self):
        if self.connection_pool:
            self.connection_pool.close()
        if self.session:
            try:
                self.session.release()
            except Exception as e:
                print(f"Unexpected error: {e}")

    def create_space(self, space_name):
        self.session.execute(
            f'CREATE SPACE IF NOT EXISTS {space_name}(vid_type=FIXED_STRING(256), partition_num=1, replica_factor=1);'
        )
        time.sleep(10)
        self.session.execute(
            f'USE {space_name}; CREATE TAG IF NOT EXISTS entity(name string);')
        self.session.execute(
            f'USE {space_name}; CREATE EDGE IF NOT EXISTS relationship(relationship string);'
        )
        self.session.execute(
            f'USE {space_name}; CREATE TAG INDEX IF NOT EXISTS entity_index ON entity(name(256));'
        )
        time.sleep(10)

    def drop_space(self, space_name):
        if not isinstance(space_name, list):
            space_name = [space_name]
        for space in space_name:
            self.session.execute(f'drop space {space}')

    def info(self, space_name):
        result = self.session.execute(
            f'use {space_name}; submit job stats; show stats;')
        print(result)
        print_resp(result)

    def count_edges(self, space_name):
        result = self.session.execute(
            f'use {space_name}; MATCH (m)-[e]->(n) RETURN COUNT(*);')
        print_resp(result)

    def show_space(self):
        result = self.session.execute('SHOW SPACES;')
        print_resp(result)

    def show_edges(self, space_name, limits):
        result = self.session.execute(
            f'use {space_name}; MATCH ()-[e]->() RETURN e LIMIT {limits};')
        print_resp(result)

    def clear(self, space_name):
        query = f'CLEAR SPACE {space_name};'
        self.session.execute(query)

    def save_triplets(self, space_name, file_path=None):
        if not file_path:
            file_path = space_name + '_triplets.json'

        all_triples = self.get_triplets(space_name=space_name)

        with open(file_path, 'w', encoding='utf-8') as file:
            json.dump(all_triples, file, ensure_ascii=False, indent=2)
            print(f'save {len(all_triples)} triples to {file_path}.')

    def get_triplets(self, space_name):
        result = self.session.execute(
            f'use {space_name}; MATCH (n1)-[e]->(n2) RETURN n1, e, n2;')

        all_triples = []

        if result.row_size() > 0:
            for row in result.rows():
                values = row.values

                head, relation, tail = '', '', ''

                for value in values:
                    if value.field == 9:  # 对应 Vertex
                        vertex = value.get_vVal()
                        if not head:
                            head = vertex.vid.get_sVal().decode('utf-8')
                        else:
                            tail = vertex.vid.get_sVal().decode('utf-8')

                    elif value.field == 10:  # 对应 Edge
                        edge = value.get_eVal()
                        relation = edge.props.get(
                            b'relationship').get_sVal().decode('utf-8')

                triplet = [head, relation, tail]
                all_triples.append(triplet)
        else:
            print(f'No triplets found {space_name}.')

        all_triples = set(tuple(triplet) for triplet in all_triples)
        all_triples = [list(triplet) for triplet in all_triples]

        return all_triples


class NebulaDB:

    def __init__(self,
                 space_name,
                 log_file='./database/nebula.log',
                 server_ip='127.0.0.1',
                 server_port='9669',
                 create=False,
                 verbose=False):
        #  verbose=False, retriever=False, llm_env=None):
        self.log_file = log_file
        self.server_ip = server_ip
        self.server_port = server_port

        os.environ["NEBULA_USER"] = "root"
        os.environ["NEBULA_PASSWORD"] = "nebula"  # default is "nebula"
        os.environ["NEBULA_ADDRESS"] = f"{self.server_ip}:{self.server_port}"

        self.space_name = space_name
        self.edge_types = ['relationship']
        self.rel_prop_names = ['relationship']
        self.tags = ['entity']
        self.client = NebulaClient()
        self.verbose = verbose
        self.store: NebulaGraphStore = None

        try:
            self.store, self.storage_context = self.init_nebula_store()
        except Exception:
            print(
                f'please use NebulaClient().create() to create space {self.space_name}!!!\n\n\n'
            )
        self.graph_schema = self.store.get_schema(refresh=None)

        self.retriever = None

        self.triplet2id, self.triplet_embeddings = self.generate_embedding()
        self.entities = self.get_all_entities()

    def __del__(self):
        del self.client

    def init_nebula_store(self):
        nebula_store = NebulaGraphStore(
            space_name=self.space_name,
            edge_types=self.edge_types,
            rel_prop_names=self.rel_prop_names,
            tags=self.tags,
        )
        storage_context = StorageContext.from_defaults(
            graph_store=nebula_store)
        return nebula_store, storage_context

    def upsert_triplet(self, triplet: Tuple[str, str, str]):
        self.store.upsert_triplet(*triplet)

    def get_storage_context(self):
        return self.storage_context

    def get_space_name(self):
        return self.space_name

    def get_index(self):
        return load_index_from_storage(self.storage_context)

    def process_docs(self,
                     documents,
                     triplets_per_chunk=10,
                     include_embeddings=True,
                     data_dir='./storage_graph',
                     extract_fn=None,
                     cache=True):

        # TODO: use rebel to extract the kg elements.

        # filter documents
        # filter_documents = [doc for doc in documents if not is_file_processed(self.log_file, doc.id_)]
        # print(f'filter {len(documents) - len(filter_documents)} documents, last {len(filter_documents)} documents.')
        # documents = filter_documents

        # if len(documents) == 0:
        #     return

        # kg_index = KnowledgeGraphIndex.from_documents(
        #     documents,
        #     storage_context=self.storage_context,
        #     max_triplets_per_chunk=triplets_per_chunk,
        #     space_name=self.space_name,
        #     edge_types=self.edge_types,
        #     rel_prop_names=self.rel_prop_names,
        #     tags=self.tags,
        #     include_embeddings=True,
        #     show_progress=True,
        # )
        print(os.getcwd(), data_dir)
        index_loaded = False
        if cache:
            try:
                storage_context = StorageContext.from_defaults(
                    persist_dir=data_dir, graph_store=self.store)
                kg_index = load_index_from_storage(
                    storage_context=storage_context,
                    # service_context=service_context,
                    max_triplets_per_chunk=triplets_per_chunk,
                    space_name=self.space_name,
                    edge_types=self.edge_types,
                    rel_prop_names=self.rel_prop_names,
                    tags=self.tags,
                    verbose=True,
                    show_progress=True,
                )
                index_loaded = True
                print(f"graph index load from {data_dir}.")
                return kg_index
            except Exception:
                index_loaded = False

        if not index_loaded:
            kg_index = KnowledgeGraphIndex.from_documents(
                documents,
                storage_context=self.storage_context,
                kg_triplet_extract_fn=extract_fn,
                # service_context=service_context,
                max_triplets_per_chunk=triplets_per_chunk,
                space_name=self.space_name,
                edge_types=self.edge_types,
                rel_prop_names=self.rel_prop_names,
                tags=self.tags,
                include_embeddings=True,
                show_progress=True,
            )
        if cache:
            kg_index.storage_context.persist(persist_dir=data_dir)
            print(f"kg index store to {data_dir}.")
        # for doc in documents:
        #     append_log(self.log_file, doc.id_)
        return kg_index

    def get_rel_map(self, entities, depth=2, limit=30):
        rel_map: Optional[Dict] = self.store.get_rel_map(entities,
                                                         depth=depth,
                                                         limit=limit)
        return rel_map

    def set_retriever(self, llm_env, limit=30):
        self.retriever = KnowledgeGraphRAGRetriever(
            storage_context=self.storage_context,
            graph_traversal_depth=2,
            retriever_mode='keyword',
            verbose=False,
            entity_extract_template=llm_env.keyword_extract_prompt_template,
            synonym_expand_template=llm_env.synonym_expand_prompt_template,
            # clean_kg_sequences_fn=self.clean_kg_sequences,
            max_knowledge_sequence=limit)

    def get_entities(self, query_str: str) -> List[str]:
        """Get entities from query string."""
        return self.retriever._get_entities(query_str)

    def _get_knowledge_sequence(
            self,
            entities: List[str]) -> Tuple[List[str], Optional[Dict[Any, Any]]]:
        return self.retriever._get_knowledge_sequence(entities)

    def build_nodes(
            self,
            knowledge_sequence: List[str],
            rel_map: Optional[Dict[Any, Any]] = None) -> List[NodeWithScore]:
        if len(knowledge_sequence) == 0:
            print_text("> No knowledge sequence extracted from entities.\n",
                       color='red')
            return []

        _new_line_char = ", "
        context_string = (
            # f"The following are knowledge sequence in max depth"
            # f" {self._graph_traversal_depth} "
            # f"in the form of directed graph like:\n"
            # f"`subject -[predicate]->, object, <-[predicate_next_hop]-,"
            # f" object_next_hop ...`"
            # f" extracted based on key entities as subject:\n"
            # f"{_new_line_char.join(knowledge_sequence)}"
            f"{_new_line_char.join(knowledge_sequence)}")

        if self.verbose:
            print_text(f"Graph RAG context:\n{context_string}\n", color="blue")

        rel_node_info = {
            "kg_rel_map": rel_map,
            "kg_rel_text": knowledge_sequence,
        }
        metadata_keys = ["kg_rel_map", "kg_rel_text"]

        if self.graph_schema != "":
            rel_node_info["kg_schema"] = {"schema": self.graph_schema}
            metadata_keys.append("kg_schema")
        node = NodeWithScore(node=TextNode(
            text=context_string,
            score=1.0,
            metadata=rel_node_info,
            excluded_embed_metadata_keys=metadata_keys,
            excluded_llm_metadata_keys=metadata_keys,
        ))
        return [node]

    def get_knowledge_sequence(self, rel_map):
        knowledge_sequence = []
        if rel_map:
            knowledge_sequence.extend([
                str(rel_obj) for rel_objs in rel_map.values()
                for rel_obj in rel_objs
            ])
        else:
            print("> No knowledge sequence extracted from entities.")
            return []
        return knowledge_sequence

    def clean_sequence(self,
                       sequence,
                       name_pattern=r'(?<=\{name: )([^{}]+)(?=\})',
                       edge_pattern=r'(?<=\{relationship: )([^{}]+)(?=\})'):
        '''
        kg result: 'James{name: James} -[relationship:{relationship: Joined}]-> Michael jordan{name: Michael jordan}'

        clean the kg result above to James -Joined-> Michael jordan
        '''
        names = re.findall(name_pattern, sequence)
        edges = re.findall(edge_pattern, sequence)
        assert len(names) == sequence.count('{name:')
        assert len(edges) == sequence.count('{relationship:')
        for name in names:
            sequence = sequence.replace(f'{{name: {name}}}', '')
        for edge in edges:
            sequence = sequence.replace(
                f'[relationship:{{relationship: {edge}}}]', f'{edge}')
        return sequence

    def clean_kg_sequences(self, knowledge_sequence):
        exit(0)  # remove this function, any dependency?
        # clean_knowledge_sequence = [
        #     self.clean_sequence(seq) for seq in knowledge_sequence
        # ]
        # return clean_knowledge_sequence

    def clean_rel_map(self, rel_map):
        name_pattern = r'(?<=\{name: )([^{}]+)(?=\})'
        clean_rel_map = {}
        for entity, sequences in rel_map.items():
            name = re.findall(name_pattern, entity)[0]
            clean_ent = entity.replace(f'{{name: {name}}}', '')
            clean_seq = [self.clean_sequence(seq) for seq in sequences]
            clean_rel_map[clean_ent] = clean_seq
        return clean_rel_map

    def drop(self):
        self.client.drop_space(self.space_name)

    def info(self):
        self.client.info(self.space_name)

    def count_edges(self):
        self.client.count_edges(self.space_name)

    def show_edges(self, limits=10):
        self.client.show_edges(self.space_name, limits)

    def clear(self):
        self.client.clear(self.space_name)

    def show_space(self):
        self.client.show_space()

    def get_triplets(self):
        return self.client.get_triplets(self.space_name)

    def save_triplets(self, file_path=None):
        self.client.save_triplets(self.space_name, file_path)

    def get_all_entities(self):
        all_triplets = self.get_triplets()

        left_entities = [triplet[0] for triplet in all_triplets]
        right_entities = [triplet[2] for triplet in all_triplets]
        entities = set(left_entities + right_entities)

        print(f'triplets: {len(all_triplets)}, entities: {len(entities)}')
        # print(list(entities)[:10])
        return entities

    def generate_embedding(self):
        file_path = f'/home/hdd/dataset/rag-data/{self.space_name}-triplet-embedding.npz'

        if file_exist(file_path):
            print(f"load embedding from {file_path}")
            loaded_data = np.load(file_path, allow_pickle=True)
            triplet2id = loaded_data['triplet2id'].item()
            triplet_embeddings = loaded_data['triplet_embeddings']

            return triplet2id, triplet_embeddings

        all_triplets = self.get_triplets()
        triplet2id = {}
        all_triplets_str = []
        for i, triplet in enumerate(all_triplets):
            triplet_str = ' '.join(triplet)
            triplet2id[triplet_str] = i
            all_triplets_str.append(triplet_str)

        embed_model = EmbeddingEnv(embed_name="BAAI/bge-small-en-v1.5",
                                   embed_batch_size=10)

        all_embeddings = []

        step = 400
        n_triplets = len(all_triplets_str)
        for start in range(0, n_triplets, step):
            input_texts = all_triplets_str[start:min(start + step, n_triplets)]
            # print(input_texts)
            embeddings = embed_model.get_embeddings(input_texts)
            all_embeddings += embeddings
            # break

        # for i, triplet in enumerate(all_triplets_str):
        #     print(i, triplet)
        #     embedding = embed_model.get_embedding(triplet)
        #     assert np.allclose(embedding, all_embeddings[i], atol=1e-4), i

        all_embeddings_np = np.array(all_embeddings, dtype=float)

        np.savez(file_path,
                 triplet2id=triplet2id,
                 triplet_embeddings=all_embeddings_np)

        print(
            f'triplet embeddings ({all_embeddings_np.shape}) saved to {file_path}'
        )
        return triplet2id, all_embeddings_np

    def load_triplets_embedding(self, file_path):

        self.client.save_triplets(self.space_name, file_path)

    def execute(self, query):
        result = self.store.execute(query)
        return result

    def two_hop_parse_triplets(self, query):
        # 定义正则表达式模式
        two_hop_pattern1 = re.compile(
            r'(.+) <-(?<! )(.+?)(?<! )- (.+) -(?<! )(.+?)(?<! )-> (.+)')
        two_hop_pattern2 = re.compile(
            r'(.+) <-(?<! )(.+?)(?<! )- (.+) <-(?<! )(.+?)(?<! )- (.+)')
        two_hop_pattern3 = re.compile(
            r'(.+) -(?<! )(.+?)(?<! )-> (.+) -(?<! )(.+?)(?<! )-> (.+)')
        two_hop_pattern4 = re.compile(
            r'(.+) -(?<! )(.+?)(?<! )-> (.+) <-(?<! )(.+?)(?<! )- (.+)')

        one_hop_pattern5 = re.compile(r'(.+) -(?<! )(.+?)(?<! )-> (.+)')
        one_hop_pattern6 = re.compile(r'(.+) <-(?<! )(.+?)(?<! )- (.+)')

        match = two_hop_pattern1.match(query)
        if match:
            entity1, relation1, entity2, relation2, entity3 = match.groups()
            return [(entity2, relation1, entity1),
                    (entity2, relation2, entity3)]

        match = two_hop_pattern2.match(query)
        if match:
            entity1, relation1, entity2, relation2, entity3 = match.groups()
            return [(entity2, relation1, entity1),
                    (entity3, relation2, entity2)]

        match = two_hop_pattern3.match(query)
        if match:
            entity1, relation1, entity2, relation2, entity3 = match.groups()
            return [(entity1, relation1, entity2),
                    (entity2, relation2, entity3)]

        match = two_hop_pattern4.match(query)
        if match:
            entity1, relation1, entity2, relation2, entity3 = match.groups()
            return [(entity1, relation1, entity2),
                    (entity3, relation2, entity2)]

        match = one_hop_pattern5.match(query)
        if match:
            entity1, relation1, entity2 = match.groups()
            return [(entity1, relation1, entity2)]

        match = one_hop_pattern6.match(query)
        if match:
            entity1, relation1, entity2 = match.groups()
            return [(entity2, relation1, entity1)]

        assert False, query

    def rel_map_to_triplets(self, clean_map):
        all_triplets = set()
        for rels in clean_map.values():
            triplets, _ = self.two_hop_parse_multi_triplets(rels)
            all_triplets.update(triplets)
        return all_triplets

    def kg_seqs_to_triplets(self, kg_seqs):
        time_parse_triplet = -time.time()
        all_triplets = []
        for rel in kg_seqs:
            for triplet in self.two_hop_parse_triplets(rel):
                all_triplets.append(triplet)
        all_triplets = set(all_triplets)
        time_parse_triplet += time.time()
        print(f"parse triplets {time_parse_triplet}")
        # assert set(all_triplets) == set(all_triplets1)

        return all_triplets

    def two_hop_parse_multi_triplets(self, queries):
        triplets = []
        rel_to_entities = {}
        for query in queries:
            query_triplets = self.two_hop_parse_triplets(query)
            triplets += query_triplets
            if query not in rel_to_entities:
                rel_to_entities[query] = set()
            for triplet in query_triplets:
                rel_to_entities[query].add(triplet[0])
                rel_to_entities[query].add(triplet[2])
        return triplets, rel_to_entities


def test_save_triplets(db: NebulaDB):
    # NameList = ['llama27btest','llama213btest','llama270btest','chatgpttest','rebeltest','vicuna7btest','vicuna33btest','vicuna13btest']
    db.save_triplets()


def test_generate_embedding_for_triplets(db: NebulaDB):
    triplet2id, embeddings = db.generate_embedding()

    embed_model = EmbeddingEnv(embed_name="BAAI/bge-small-en-v1.5",
                               embed_batch_size=10)

    idx = 0
    for triplet_str, embedding in zip(triplet2id, embeddings):
        # triplet_str = ' '.join(triplet)
        embedding1 = np.array(embed_model.get_embedding(triplet_str),
                              dtype=float)
        # print(sum(embedding1 - embedding))
        # print(embedding)
        # print(embedding1)
        assert np.allclose(embedding1, embedding, atol=1e-4)
        print(f"check idx {idx} embedding")
        idx += 1

    print(len(triplet2id), embeddings.shape)


def test_rel_map(db: NebulaDB):
    entities = ['Lebron james', 'James']
    entities = ['Lebron james']
    entities = ['Lakers', 'James']
    entities = ['James', 'Lakers']
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    print_text(f"rel_map: {rel_map}\n", color='yellow')
    print_text(f"rel_map has {len(rel_map)} entities, {rel_map.keys()}\n",
               color='red')


def test_clean(db: NebulaDB):
    entities = ['James', 'Lakers']
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    print_text(f"rel_map: {rel_map}\n", color='yellow')

    knowledge_sequence = db.get_knowledge_sequence(rel_map)
    print_text(f"\nknowledge_sequence: {knowledge_sequence}\n", color='yellow')

    clean_knowledge_sequence = db.clean_kg_sequences(knowledge_sequence)
    print_text(f"\nclean_knowledge_sequence: {clean_knowledge_sequence}\n",
               color='yellow')

    clean_rel_map = db.clean_rel_map(rel_map)
    print_text(f"\nclean_rel_map: {clean_rel_map}\n", color='yellow')


def test_build_nodes(db: NebulaDB):
    entities = ['Lakers']
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    rel_map1 = db.clean_rel_map(rel_map)
    kg_seq1 = [seq for _, seqs in rel_map1.items() for seq in seqs]
    print_text(f"\nkg_seq1: {kg_seq1}\n", color='yellow')

    entities = ['James']
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    rel_map2 = db.clean_rel_map(rel_map)
    kg_seq2 = db.get_knowledge_sequence(rel_map)
    kg_seq2 = db.clean_kg_sequences(kg_seq2)
    print_text(f"\nkg_seq2: {kg_seq2}\n", color='yellow')

    assert len(set(rel_map1.keys()) & set(rel_map2.keys())) == 0
    all_rel_map = {**rel_map1, **rel_map2}
    all_kg_seq = kg_seq1 + kg_seq2

    print(f'all_rel_map: {len(all_rel_map)}')
    print(f'all_kg_seq: {len(all_kg_seq)}')
    # print_text(f"\nall_rel_map: {all_rel_map}\n", color='yellow')
    # print_text(f"\nall_kg_seq: {all_kg_seq}\n", color='yellow')

    nodes = db.build_nodes(all_rel_map, all_kg_seq)
    print_text(f"\nnodes: {nodes}\n", color='blue')


def test_parse_2_hop_rel(db: NebulaDB):
    rels = [
        'U.s. <-Was beaten by- Japan <-Best motion picture - non english language- Drive my car',
        'U.s. -Unreasonably suppressing-> Tiktok <-Used in video- Blade runner 2049 - synthwave goose'
    ]

    # U.s. <-Was beaten by- Japan <-Best motion picture - non english language- Drive my car
    # U.s. -Unreasonably suppressing-> Tiktok <-Used in video- Blade runner 2049 - synthwave goose

    triplets, rel_to_entities = db.two_hop_parse_multi_triplets(rels)

    print(triplets)

    # [('Japan', 'Was beaten by', 'U.s.'), ('non english language- Drive my car', 'Best motion picture ', 'Japan')]

    # if not questions:
    #     questions = """Elon musk <-Led by- Team -Play-> Next time
    # Elon musk <-Reports to- Linda yaccarino -Is-> The new ceo of twitter
    # Shaw <-Found work for- Lee <-Followed- Shaw's mother
    # Shaw <-Found work for- Lee -Is-> Harry higgs
    # Shaw <-Found work for- Lee -Will be-> Star
    # Shaw -Dropped-> George -Has-> No vacation days left
    # Shaw -Agreed to-> Marriage -Took place-> Covent garden
    # Shaw -Agreed to-> Marriage <-Beautiful music- Mitchell
    # Shaw -Was tempted by-> Fascism <-Suffered under- Pinocchio
    # """

    entities = ['Twitter', 'Elon musk']
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    clean_map = db.clean_rel_map(rel_map)
    kg_seqs = db.get_knowledge_sequence(clean_map)
    print_text(f"kg_seqs: {len(kg_seqs)} word {len(str(kg_seqs))}\n",
               color='red')

    print_text(f"\nclean_map: {clean_map}\n", color='yellow')

    all_triplets = set()
    for keyword, rels in clean_map.items():
        # print('###', keyword)
        # for rel in rels:
        #     print(rel)
        #     result = db.two_hop_parse_triplets(rel)
        # if result:
        #     print(result)
        # else:
        #     print(f"No match found for query: {rel}")

        triplets, rel_to_entities = db.two_hop_parse_multi_triplets(rels)

        # print(triplets)

        # for triplet in triplets:
        #     print(triplet)
        # print(len(triplets))
        all_triplets.update(triplets)

    print_text(
        f"all_triplets {all_triplets} {len(all_triplets)} word {len(str(all_triplets))}\n",
        color='red')

    all_triplets2 = db.rel_map_to_triplets(clean_map=clean_map)
    all_triplets3 = db.kg_seqs_to_triplets(kg_seqs=kg_seqs)

    print_text(
        f"all_triplets2 {len(all_triplets2)} word {len(str(all_triplets2))}\n",
        color='red')
    print_text(
        f"all_triplets3 {len(all_triplets3)} word {len(str(all_triplets3))}\n",
        color='red')

    assert all_triplets == all_triplets2 == all_triplets3


def query_time(
    nebula_db: NebulaDB,
    entities,
    limit=30,
):
    # all_time = []
    for en in entities:
        # start_time = time.time()
        rel_map = nebula_db.get_rel_map(en, limit=limit)
        for k, v in rel_map.items():
            print('############', k)
            for rel in v:
                print(rel)
        print()

        clean_rel_map = nebula_db.clean_rel_map(rel_map)
        # print(clean_rel_map)

        for k, v in clean_rel_map.items():
            print('############', k)
            for rel in v:
                print(rel)

        # knowledge = nebula_db.clean_kg_sequences()
        # end_time = time.time()
        # all_time.append(end_time - start_time)
        # print(f'{en} rel_map:', ret)
        # print(len(ret.keys()), len(ret.values()[0]))
        # print(f"{en} cost {end_time-start_time:.3f}")

    # print('all query time: ', [f'{x:.2f}' for x in all_time])
    # print('avg:', np.average(all_time))
    # print('sum:', np.sum(all_time))


def test_query_time(nebula_db: NebulaDB):

    #     ret = nebula_db.execute("""
    # # MATCH (talent:entity {name: 'Talent'})-[:relationship*2]-(neighbor)
    # # RETURN DISTINCT neighbor
    # # LIMIT 30

    # MATCH (sub:entity {name: 'Talent'})-[r*1..2]-(neighbor)
    # RETURN DISTINCT r
    # LIMIT 30
    #                             """)

    #     print(ret)

    # q1 = "Which company won Yahoo Finance's 2022 'Company of the Year' Award?"
    # q1_entity = [
    #     'Honoree', 'Yahoo', 'Award', 'Year', 'Recognition', 'Google',
    #     'Organization', 'Company', 'Company of the Year Award', 'Finance',
    #     'Yahoo Finance', 'Financial', '2022', 'Winner', 'Award Winner'
    # ]

    q1_entity = [
        'Top two contestants', 'Finale', "America's Got Talent", 'Talent',
        'Top', 'Contestants', 'Season 17'
    ]
    q1_entity = [
        'Top two contestants', 'Finale', "America's Got Talent", 'Top',
        'Contestants', 'Season 17', 'Talent'
    ]
    query_time(nebula_db, [q1_entity], limit=30)

    # q2 = "How much did Elon Musk bought Twitter?"
    # q2_entity = [
    #     'Twitter', 'Musk', 'Elon', 'Acquisition', 'media', 'expense',
    #     'platform', 'financial', 'tech giant', 'Elon Musk',
    #     'Social media platform', 'Purchase', 'buyout', 'Social', 'transaction',
    #     'entrepreneur', 'financial transaction', 'tech', 'giant', 'Cost'
    # ]
    # query_time(nebula_db, [q2_entity], limit=30)


def test_semantic_pruning(nebula_db: NebulaDB):
    # q1_entity = [
    #     'Top two contestants', 'Finale', "America's Got Talent", 'Top',
    #     'Contestants', 'Season 17', 'Talent'
    # ]

    q1_entity = [
        'Top two contestants', 'Finale', "America's Got Talent", 'Talent',
        'Top', 'Contestants', 'Season 17'
    ]

    question = "Who were the top two contestants in the America's Got Talent Season 17 finale?"

    # q1_entity = ['Wallis', 'Susie', 'Susie wallis', 'Film', 'Actress', 'Movie star', 'Motion picture', 'Flick', 'Movie', 'Searches', 'Star', 'Susie searches', 'Picture', 'Motion']

    # question = "Who stars as Susie Wallis in Susie Searches?"

    # # ['Kiersey Clemons']

    # q1_entity = ['New', 'Who', 'Doctor who', 'Companion', 'Doctor', 'Character']
    # question = "Who is the Doctor's new companion in Doctor Who?"

    # question =  "Who will be playing the role of Billy Batson in Shazam! Fury of the Gods?"

    # q1_entity = ['Shazam', 'Divine beings', 'Cosmic', 'Actor', 'Deities', 'Batson', 'Entities', 'Supreme', 'Fury', 'Beings', 'Gods: deities', 'Billy', 'Divine', 'Gods', 'Billy batson', 'Supreme beings', 'Casting', 'Cosmic entities', 'Fury of the gods']

    rel_map = nebula_db.get_rel_map(q1_entity, limit=3000)

    # for k, v in rel_map.items():
    #     print('############', k)
    #     for rel in v:
    #         print(rel)
    # print()

    clean_rel_map = nebula_db.clean_rel_map(rel_map)
    knowledge_sequence = nebula_db.get_knowledge_sequence(clean_rel_map)

    semantic_pruning(question, knowledge_sequence, clean_rel_map, topk=30)

    kg_triplets = nebula_db.kg_seqs_to_triplets(knowledge_sequence)
    semantic_pruning_triplets(question, kg_triplets, topk=30)


def test_semantic_pruning_cache(nebula_db: NebulaDB):

    # q1_entity = ['United states', 'States', 'Persona', 'Leisure', 'Leisure time', 'Earnings', 'You', 'Avatar', 'U', 'Profits', 'Debut', 'U.s.', 'United', 'Time', 'Weekend', 'Introduction']

    # q1_entity = ['Ending', 'Last', 'Season', 'Season finale', 'The endgame', 'Last episode', 'Tv', 'Final', 'Final installment', 'Endgame', 'Episode', 'Closing', 'Installment', 'Show', 'Conclusion', 'Finale', 'Last chapter', 'Genre', 'Culmination.', 'Climax', 'Chapter', 'Tv show']

    q1_entity = [
        'Shou zi chew', 'Ceo', 'Congressional', 'Chew', 'Zi', 'Hearing',
        'Shou', 'Congressional hearing', 'Tiktok'
    ]

    q1_entity = [
        "Children's information", 'Fine', "Kids' information", 'Kids',
        'Content', 'Children', 'Meta', "Children's content",
        'Social media safety', 'Online', "Minors' safeguard", 'Youngsters',
        "Youngsters' details", 'Online security', 'Information', 'Safeguard',
        'Safety', 'Minors', 'Details', 'Media', 'Instagram', 'Social',
        'Security'
    ]

    # question = "Who were the top two contestants in the America's Got Talent Season 17 finale?"

    rel_map = nebula_db.get_rel_map(q1_entity, limit=3000)

    clean_rel_map = nebula_db.clean_rel_map(rel_map)
    knowledge_sequence = nebula_db.get_knowledge_sequence(clean_rel_map)

    for kg in knowledge_sequence:
        print(kg)

    print()

    kg_triplets = nebula_db.kg_seqs_to_triplets(knowledge_sequence)

    for kg in kg_triplets:
        print(kg)

    kg_triplets = [' '.join(triplet) for triplet in kg_triplets]
    kg_triplets = [
        triplet for triplet in kg_triplets if triplet in nebula_db.triplet2id
    ]

    for triplet in kg_triplets:
        if triplet not in nebula_db.triplet2id:
            print(triplet)
        # assert triplet in nebula_db.triplet2id, triplet

    embedding_idxs = [nebula_db.triplet2id[triplet] for triplet in kg_triplets]
    embeddings = nebula_db.triplet_embeddings[embedding_idxs]

    print(len(embedding_idxs), embeddings.shape)

    exit(0)


def test_ppr(db: NebulaDB):
    entities = ['Twitter', 'Elon musk']
    question = 'What relation between Twitter and Elon musk'
    # rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30000)
    clean_map = db.clean_rel_map(rel_map)
    print_text(f"\nclean_map: {clean_map}\n", color='yellow')

    all_rels = []
    for rels in clean_map.values():
        all_rels += rels
    print('relations:', len(all_rels))

    triplets, rel_to_entities = db.two_hop_parse_multi_triplets(all_rels)

    filter_rels, filter_triplets = filter_pr_rels(question,
                                                  entities,
                                                  triplets,
                                                  rel_to_entities,
                                                  max_ent=5)

    # for rel in filter_rels:
    #     print(rel)
    # print('filter_rels', len(filter_rels))

    # for rel in filter_triplets:
    #     print(rel)
    # print('filter_triplets', len(filter_triplets))

    return filter_rels, filter_triplets


if __name__ == '__main__':

    # space_name = 'test'
    # client = NebulaClient()
    # client.show_space()
    # client.info(space_name)
    # client.count_edges(space_name)
    # client.show_edges(space_name, 5)

    # # create space
    # client = NebulaClient()
    # client.create_space('crag_small')
    # client.show_space()
    # exit(0)

    # # drop space
    # client.drop_space('rgb')
    # client.clear('rgb')

    space_name = 'test'
    space_name = 'kelm_1m'
    space_name = 'rgb_llama2_70b'
    space_name = 'rgb'
    db = NebulaDB(space_name)
    db.show_space()
    # db.show_edges()
    db.info()
    db.count_edges()
    db.show_space()

    # test_parse_2_hop_rel(db)
    # test_rel_map(db)
    # test_clean(db)
    # test_build_nodes(db)
    # test_save_triplets(db)
    # test_generate_embedding_for_triplets(db)
    # test_query_time(db)
    # test_ppr(db)
    # test_semantic_pruning(db)
    # test_semantic_pruning_cache(db)
    # db.all_entities()
