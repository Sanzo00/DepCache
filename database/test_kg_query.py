import argparse

from llama_index.core.utils import print_text

from database.nebulagraph import NebulaDB


def func():
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        # required=True,
        default="test",
        type=str,
        help="db name, e.g. test.",
    )

    # space_name = 'test'
    space_name = "rgb_llama2_70b"
    db = NebulaDB(space_name)

    # db.show_edges()
    db.info()
    db.count_edges()
    # db.show_space()

    entities = ["Twitter", "Elon musk"]
    rel_map = db.get_rel_map(entities=entities, depth=2, limit=30)
    clean_map = db.clean_rel_map(rel_map)
    print_text(f"\nclean_map: {clean_map}\n", color="yellow")

    print(rel_map.keys())
    print(clean_map.keys())
    kg_seq = db.get_knowledge_sequence(rel_map)
    print_text(f"\nkg_seq: {kg_seq}\n", color="yellow")
    print(type(rel_map))
    print(type(kg_seq), type(kg_seq[0]))

    clean_kg_seq = db.clean_kg_sequences(kg_seq)
    print_text(f"\nclean_kg_seq: {clean_kg_seq}\n", color="yellow")

    # rel_map2 = db.clean_rel_map(rel_map)
