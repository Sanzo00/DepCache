from database.nebulagraph import NebulaDB
from database.milvus import MilvusDB
# from database.nebulagraph import NebulaClient
import argparse
from utils.utils import file_exist
import os

# def other_op():
# milvus_db.clear()
# nebula_db.clear()
# exit(0)

# # drop space
# client.drop_space('rgb')
# client.clear('rgb')

# client usage
# space_name = 'llamaindex'

# nebula_db = NebulaDB(db_name)
# # nebula_db.count_edges()
# # nebula_db.info()
# nebula_db.show_space()
# nebula_db.create_space('lpz-test')

# exit(-1)

# db_name = 'lpztest'
# nebula_db = NebulaDB(db_name)
# nebula_db.info()

# milvus_db = MilvusDB(db_name, 1536, overwrite=False, store=True)

# milvus_db.create()
# db_name = 'rgb_bge'
# milvus_db = MilvusDB('rgb_bge', 1024, overwrite=False, store=True)
# milvus_db.create()
# milvus_db.client.drop_collection('hello_milvus')


def func():
    pass


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="database info")
    parser.add_argument("--db",
                        required=True,
                        type=str,
                        help="db name, e.g. test.")
    parser.add_argument("--dim",
                        required=True,
                        type=str,
                        help="vector dim, e.g. 1024")

    parser.add_argument("--clear",
                        default=None,
                        type=str,
                        help="clear db. e.g. vector, kg, all")

    parser.add_argument("--save_kg",
                        default=None,
                        type=str,
                        help="dir to save the kg triplets.")

    # parser.add_argument('--save', action='store_true', help='save kg triplets.')

    args = parser.parse_args()
    db_name = args.db
    print(f'db_name: {db_name}')

    # # create space
    ################ create database ################
    # nebula_client = NebulaClient()
    # nebula_client.create_space(db_name)
    # nebula_client.show_space()

    # milvus_db = MilvusDB(db_name, args.dim, overwrite=True, store=True)
    # milvus_db.show_all_collections()
    # exit(-1)
    ################ create database ################

    nebula_db = NebulaDB(db_name)
    milvus_db = MilvusDB(db_name, args.dim, overwrite=False, store=True)

    if args.clear == 'kg' or args.clear == 'all':
        nebula_db.clear()
        print(f'clear nebula_db {db_name}')
    if args.clear == 'vector' or args.clear == 'all':
        milvus_db.clear()
        print(f'clear milvus_db {db_name}')

    # nebula_db.show_space()
    # milvus_db.show_all_collections()

    milvus_db.show_collections_stats()
    nebula_db.count_edges()
    nebula_db.info()

    # milvus_db.show_collections_schema()

    if args.save_kg:
        # dir_name = os.path.dirname(args.save_kg)
        assert file_exist(args.save_kg), f"{args.save_kg} not exist!"
        file_path = os.path.join(args.save_kg, f'{args.db}.txt')
        nebula_db.show_triplets(file_path=file_path)
