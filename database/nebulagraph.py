import os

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

# import sys
# sys.path.append('.')
# sys.path.append('..')

from database.FormatResp import print_resp
import time
# from database.utils import *

# from utils.openai_env import service_context
from llama_index.core import load_index_from_storage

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
        pass
        # if self.connection_pool:
        #     self.connection_pool.close()
        # if self.session:
        #     self.session.release()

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


    def show_triplets(self, space_name):
        result = self.session.execute(
            f'use {space_name}; MATCH (n1)-[e]->(n2) RETURN n1, e, n2;')

        # 构建文件路径
        file_path = os.path.join('..', 'triplets', f"{space_name.replace(' ', '_')}_triplets.txt")

        # 确保目录存在
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, 'w', encoding='utf-8') as file:
            if result.row_size() > 0:
                for row in result.rows():
                    values = row.values

                    head = ''
                    relation = ''
                    tail = ''

                    for value in values:
                        if value.field == 9:  # 对应 Vertex
                            vertex = value.get_vVal()
                            if not head:
                                head = vertex.vid.get_sVal().decode('utf-8')
                            else:
                                tail = vertex.vid.get_sVal().decode('utf-8')

                        elif value.field == 10:  # 对应 Edge
                            edge = value.get_eVal()
                            relation = edge.props.get(b'relationship').get_sVal().decode('utf-8')

                    # 组装三元组
                    triplet = [head, relation, tail]
                    # print(triplet)

                    # 将三元组写入文件
                    file.write(f"{triplet}\n")
            else:
                print('No data found.')
                file.write('No data found.\n')



class NebulaDB:

    def __init__(self,
                 space_name,
                 log_file='./database/nebula.log',
                 server_ip='127.0.0.1',
                 server_port='9669',
                 create=False):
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

        try:
            self.store, self.storage_context = self.init_nebula_store()
        except Exception:
            print(
                f'please use NebulaClient().create() to create space {self.space_name}!!!\n\n\n'
            )

    def __del__(self):
        pass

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

    def show_triplets(self,limit):
        self.client.show_triplets(self.space_name,limit)


if __name__ == '__main__':
    client = NebulaClient()

    # # create space
    # client.create_space('rgb')
    # client.show_space()
    # exit(0)

    # # drop space
    # client.drop_space('rgb')
    # client.clear('rgb')

    # client usage
    space_name = 'llamaindex'
    space_name = 'rgb'
    client.show_space()
    client.info(space_name)
    client.count_edges(space_name)
    client.show_edges(space_name, 5)

    # space_name = 'test'
    # # db = NebulaDB(space_name, create=False)
    # db = NebulaDB(space_name)
    # db.info()
    # db.count_edges()
    # db.show_edges()
    # db.show_space()

    # space_name = 'llama27btest'
    NameList = ['llama27btest','llama213btest','llama270btest','chatgpttest','rebeltest','vicuna7btest','vicuna33btest','vicuna13btest']
    # space_name = 'rgb'
    # client.show_space()
    # client.info(space_name)
    # client.count_edges(space_name)
    # client.show_edges(space_name, 5)
    for space_name in NameList:
        client.show_triplets(space_name)
    # client.show_triplets('llama270btest')
