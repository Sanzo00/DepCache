from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB

if __name__ == '__main__':

    # milvus_db.clear()
    # nebula_db.clear()
    # exit(0)

    # # create space
    # client.create_space('rgb')
    # client.show_space()
    # exit(0)

    # # drop space
    # client.drop_space('rgb')
    # client.clear('rgb')

    # client usage
    # space_name = 'llamaindex'

    database_name = 'rgb'

    nebula_db = NebulaDB(database_name)
    nebula_db.count_edges()
    nebula_db.info()

    milvus_db = MilvusDB(database_name, 1536, overwrite=False, store=True)

    # database_name = 'rgb_bge'
    # milvus_db = MilvusDB('rgb_bge', 1024, overwrite=False, store=True)
    # milvus_db.create()
    milvus_db.show_collections_stats()
    milvus_db.show_all_collections()
    # milvus_db.clear()
    # milvus_db.client.drop_collection('hello_milvus')
