import argparse
import json
import os

from llama_index.core import Document, VectorStoreIndex

from data.multihop import get_multihop_info
from data.rgb import get_rgb_info
from database.milvus import MilvusDB
from utils.llm_env import EmbeddingEnv, OllamaEnv


def process_milvus_data(docs, db_name):
    milvus_db = MilvusDB(db_name, 1024, overwrite=True, store=True)

    storage_context = milvus_db.get_storage_context()

    VectorStoreIndex.from_documents(
        documents=docs,
        show_progress=True,
        storage_context=storage_context,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--db", type=str, required=True, help="database name, e.g. test."
    )

    parser.add_argument(
        "--dataset", type=str, help="rag database, e.g. rgb, multihop.", required=True
    )

    args = parser.parse_args()
    print(args)

    llm = OllamaEnv(
        "llama2:7b",
        chunk_size=512,
        chunk_overlap=20,
    )

    embed_model = EmbeddingEnv(
        embed_name="BAAI/bge-large-en-v1.5",
    )

    home_dir = os.path.expanduser("~")
    db_name = args.db
    dataset = args.dataset

    if args.dataset == "rgb":
        docs = get_rgb_info("en")["texts"]
    elif args.dataset == "rgbintegration":
        docs = get_rgb_info("en_int")["texts"]
    elif args.dataset == "multihop":
        docs = get_multihop_info()["texts"]
    else:
        raise NotImplementedError

    print(f"all_docs: {len(docs)}")

    process_milvus_data(docs, db_name)
