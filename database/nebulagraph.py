import os

from llama_index.core import StorageContext
from llama_index.core import KnowledgeGraphIndex
# from llama_index.core.graph_stores.nebula import NebulaGraphStore
from llama_index.legacy.graph_stores.nebulagraph import NebulaGraphStore

from nebula3.common.ttypes import ErrorCode
from nebula3.gclient.net import Connection
from nebula3.gclient.net.SessionPool import SessionPool
from nebula3.Config import SessionPoolConfig
from nebula3.common import *
from .FormatResp import print_resp

from .utils import *


class NebulaDB:
    def __init__(self, space_name, log_file='./database/nebula.log', server_ip='127.0.0.1', server_port='9669'):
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
        storage_context = StorageContext.from_defaults(graph_store=nebula_store)
        return nebula_store, storage_context
    

    def get_storage_context(self):
        return self.storage_context



    def process_docs(self, documents, triplets_per_chunk=10, include_embeddings=True):

        # TODO: use rebel to extract the kg elements.

        # filter documents
        filter_documents = [doc for doc in documents if not is_file_processed(self.log_file, doc.id_)]
        print(f'filter {len(documents) - len(filter_documents)} documents, last {len(filter_documents)} documents.')
        documents = filter_documents

        if len(documents) == 0:
            return

        kg_index = KnowledgeGraphIndex.from_documents(
            documents,
            storage_context=self.storage_context,
            max_triplets_per_chunk=triplets_per_chunk,
            space_name=self.space_name,
            edge_types=self.edge_types,
            rel_prop_names=self.rel_prop_names,
            tags=self.tags,
            include_embeddings=True,
            show_progress=True,
        )

        for doc in documents:
            append_log(self.log_file, doc.id_)

        return kg_index
    

    def query(self, query_str):
        try:
            config = SessionPoolConfig()
            conn = Connection()
            conn.open(self.server_ip, self.server_port, 1000)
            auth_result = conn.authenticate('root', 'nebula')
            assert auth_result.get_session_id() != 0

            session_pool = SessionPool('root', 'nebula', self.space_name, [(self.server_ip, self.server_port)])
            assert session_pool.init(config)
            
            resp = session_pool.execute(query_str)
            assert resp.is_succeeded(), resp.error_msg()
            print_resp(resp)
            
        except Exception as x:
            import traceback
            print(traceback.format_exc())
            exit(1)


    def count_edges(self):
        query = 'MATCH (m)-[e]->(n) RETURN COUNT(*)'
        print(fmt.format(f'count all edges'))
        self.query(query)


    def show_edges(self, limits=10):
        query = f'MATCH ()-[e]->() RETURN e LIMIT {limits}'
        print(fmt.format(f'show all edges'))
        self.query(query)
