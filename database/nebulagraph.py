import os

nebula_server_ip = '127.0.0.1'
nebula_server_port = '9669'

os.environ["NEBULA_USER"] = "root"
os.environ["NEBULA_PASSWORD"] = "nebula"  # default is "nebula"
os.environ[
    "NEBULA_ADDRESS"
] = f"{nebula_server_ip}:{nebula_server_port}"  # assumed we have NebulaGraph installed locally

space_name = "test"

edge_types, rel_prop_names = ["relationship"], [
    "relationship"
]  # default, could be omit if create from an empty kg
tags = ["entity"]  # default, could be omit if create from an empty kg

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

nebula_store = NebulaGraphStore(
    space_name=space_name,
    edge_types=edge_types,
    rel_prop_names=rel_prop_names,
    tags=tags,
)


nebula_storage_context = StorageContext.from_defaults(graph_store=nebula_store)


def nebula_process_docs(documents, triplets_per_chunk=10, include_embeddings=True):
    # TODO: Filter out documents that have been processed, which can be achieved using log files.
    # TODO: use rebel to extract the kg elements.
    kg_index = KnowledgeGraphIndex.from_documents(
        documents,
        storage_context=nebula_storage_context,
        max_triplets_per_chunk=triplets_per_chunk,
        space_name=space_name,
        edge_types=edge_types,
        rel_prop_names=rel_prop_names,
        tags=tags,
        include_embeddings=True,
        show_progress=True,
    )
    return kg_index


def nebula_execute_query(query):
    try:
        config = SessionPoolConfig()
        conn = Connection()
        conn.open(nebula_server_ip, nebula_server_port, 1000)
        auth_result = conn.authenticate('root', 'nebula')
        assert auth_result.get_session_id() != 0

        # init session pool
        session_pool = SessionPool('root', 'nebula', space_name, [(nebula_server_ip, nebula_server_port)])
        assert session_pool.init(config)
        
        resp = session_pool.execute(query)
        assert resp.is_succeeded(), resp.error_msg()
        print_resp(resp)
        
    except Exception as x:
        import traceback
        print(traceback.format_exc())
        exit(1)


def nebula_count_edges():
    query = 'MATCH (m)-[e]->(n) RETURN COUNT(*)'
    print(f'###### nebula query:{query}')
    nebula_execute_query(query)


def nebula_show_edges(limits=10):
    query = f'MATCH ()-[e]->() RETURN e LIMIT {limits}'
    print(f'###### nebula query:{query}')
    nebula_execute_query(query)
