from utils import read_json
import argparse
from database import NebulaDB

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--db',
                        type=str,
                        default=None,
                        help='database name, e.g. test.')
    parser.add_argument('--data',
                        type=str,
                        required=True,
                        help='dataset name.')

    args = parser.parse_args()
    if not args.db:
        args.db = args.data

    print(args)
    graph_db = NebulaDB(space_name=args.db)

    filename = f'/home/yuanh/rag-cache/data/triplets/{args.data}_triplets.json'

    triplet_from_file = read_json(filename)
    print(f"triplet_from_file: {len(triplet_from_file)}")

    triplet_from_file = set([tuple(triple) for triple in triplet_from_file])
    print(f"triplet_from_file: {len(triplet_from_file)}")

    triplet_from_db = graph_db.get_triplets()
    print(f"triplet_from_db: {len(triplet_from_db)}")
