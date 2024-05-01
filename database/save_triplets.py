from database.nebulagraph import NebulaDB
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        # required=True,
        default='test',
        type=str,
        help="db name, e.g. test.")

    space_name = 'test'
    # space_name = 'rgb_llama2_70b'
    db = NebulaDB(space_name)

    # db.show_edges()
    db.info()
    db.count_edges()
    # db.show_space()

    # test_rel_map(db)
    # test_clean(db)
    # test_build_nodes(db)

    db.show_triplets()
