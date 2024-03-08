import os

from llama_index.core import StorageContext
from llama_index.core import KnowledgeGraphIndex
# from llama_index.core.graph_stores.nebula import NebulaGraphStore
from llama_index.legacy.graph_stores.nebulagraph import NebulaGraphStore

# from nebula3.common.ttypes import ErrorCode
from nebula3.gclient.net import Connection
from nebula3.gclient.net.SessionPool import SessionPool
from nebula3.Config import SessionPoolConfig
# from nebula3.common import *

# import sys
# sys.path.append('.')
# sys.path.append('..')

from database.FormatResp import print_resp
# from database.utils import *

# from utils.openai_env import service_context
from llama_index.core import load_index_from_storage

fmt = "\n=== {:30} ===\n"


class NebulaDB:

    def __init__(self,
                 space_name,
                 log_file='./database/nebula.log',
                 server_ip='127.0.0.1',
                 server_port='9669'):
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

        self.store, self.storage_context = self.init_nebula_store()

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

    def get_index(self):
        return load_index_from_storage(self.storage_context)

    def process_docs(self,
                     documents,
                     triplets_per_chunk=10,
                     include_embeddings=True,
                     data_dir='./storage_graph',
                     extract_fn=None):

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
            kg_index.storage_context.persist(persist_dir=data_dir)
            print(f"kg index store to {data_dir}.")

        # for doc in documents:
        #     append_log(self.log_file, doc.id_)

        return kg_index

    def query(self, query_str, verbose=True):
        try:
            config = SessionPoolConfig()
            conn = Connection()
            conn.open(self.server_ip, self.server_port, 1000)
            auth_result = conn.authenticate('root', 'nebula')
            assert auth_result.get_session_id() != 0

            session_pool = SessionPool('root', 'nebula', self.space_name,
                                       [(self.server_ip, self.server_port)])
            assert session_pool.init(config)

            resp = session_pool.execute(query_str)
            assert resp.is_succeeded(), resp.error_msg()
            if verbose:
                print_resp(resp)

        except Exception:
            import traceback
            print(traceback.format_exc())
            exit(1)

    def count_edges(self):
        query = 'MATCH (m)-[e]->(n) RETURN COUNT(*)'
        print(fmt.format('count all edges'))
        self.query(query)

    def show_edges(self, limits=10):
        query = f'MATCH ()-[e]->() RETURN e LIMIT {limits}'
        print(fmt.format('show all edges'))
        self.query(query)

    def clear(self):
        query = f'CLEAR SPACE {self.space_name};'
        print(fmt.format(f'clear space {self.space_name}'))
        self.query(query, verbose=False)


# CREATE SPACE llamaindex(vid_type=FIXED_STRING(256), partition_num=1, replica_factor=1);
# :sleep 10;
# USE llamaindex;
# CREATE TAG entity(name string);
# CREATE EDGE relationship(relationship string);
# :sleep 10;
# CREATE TAG INDEX entity_index ON entity(name(256));

if __name__ == '__main__':
    print('hello')

    space_name = 'test'
    db = NebulaDB(space_name)
    db.show_edges()
    db.count_edges()

    db.clear()
    db.count_edges()
