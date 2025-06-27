import argparse

from llama_index.core.utils import print_text
from tqdm import tqdm
from transformers import AutoTokenizer

from data.dragonball import get_dragonball_info
from data.multihop import get_multihop_info
from data.rgb import get_rgb_info
from database.milvus import MilvusDB
from utils import create_dir, file_exist, read_json, save_to_json  # noqa
from utils.llm_env import EmbeddingEnv


class RetrieverVector(object):

    def __init__(self, db):
        self.vector_database = MilvusDB(
            db, 1024, similarity_top_k=5, overwrite=False, store=True, retriever=True
        )
        self.embedding_env = EmbeddingEnv(embed_name="BAAI/bge-large-en-v1.5")

    def format_chunks(self, retrieval_results):
        formatted_string = ""
        for i, chunk in enumerate(retrieval_results, 1):
            formatted_string += f"Chunk{i}: {chunk}\n"
        return formatted_string

    def retrieve(self, question):
        retrieval_result = []
        embedding = self.embedding_env.get_embedding(question)
        nodes = self.vector_database.retrieve_nodes(question, embedding)
        for node in nodes:
            retrieval_result.append(node.text)

        # formatted_string = format_chunks(retrieval_result)
        # print(formatted_string)

        return retrieval_result


def vector_retrieve(
    retrievervector: RetrieverVector,
    dataset: str = "rgb",
    num: int = -1,
    top_k: int = 5,
):
    """对指定数据集进行向量检索

    Args:
        retrievervector: RetrieverVector实例
        dataset: 数据集名称，可选"rgb"、"multihop"或"dragonball"
        num: 处理的问题数量，-1表示处理所有问题
        top_k: 检索的文本块数量
    """
    log_file = f"./log/retrieve_vector/{dataset}_vector_top{top_k}_num{num}.json"
    save_log_file = log_file

    data = []

    if file_exist(log_file):
        data = read_json(file_path=log_file)
        print(f"load from {log_file}")

    processed_questions = set([item["question"] for item in data])
    print(f"already process {len(processed_questions)} questions")

    if dataset == "rgb":
        rgb_info = get_rgb_info()
        questions, answers = rgb_info["questions"], rgb_info["answers"]
    elif dataset == "multihop":
        multihop_info = get_multihop_info(q_type="inference_query")
        questions, answers = multihop_info["questions"], multihop_info["answers"]
    elif dataset == "dragonball":
        dragonball_info = get_dragonball_info(
            language="en", query_type="Summarization Question"
        )
        questions, answers = dragonball_info["questions"], dragonball_info["answers"]
    else:
        raise NotImplementedError(f"dataset {dataset}")

    if num > 0:
        questions, answers = questions[:num], answers[:num]

    if len(questions) > 50:
        questions, answers = questions[:50], answers[:50]

    for i, (question, answer) in enumerate(
        tqdm(zip(questions, answers), total=len(questions))
    ):
        if question in processed_questions:
            continue
        processed_questions.add(question)

        # 检索相关文本块
        retrieval_results = retrievervector.retrieve(question)

        # 检查文本块长度
        tokenizer = AutoTokenizer.from_pretrained(
            "/home/hdd/model/Meta-Llama-3-8B-Instruct"
        )
        for idx, chunk in enumerate(retrieval_results):
            token_ids = tokenizer.encode(chunk, add_special_tokens=False)
            if len(token_ids) > 512:
                raise ValueError(
                    f"第 {i} 条问题的第 {idx} 个文本块 token 数超出 512：长度为 {len(token_ids)}"
                )

        # 只保留top_k个文本块
        if len(retrieval_results) > top_k:
            retrieval_results = retrieval_results[:top_k]

        data.append(
            {
                "id": i,
                "context": retrieval_results,
                "question": question,
                "answer": answer,
            }
        )

        save_to_json(file_path=save_log_file, data=data)

    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="rgb")
    parser.add_argument("--db", type=str, default="rgb")
    parser.add_argument("--num", type=int, default=-1)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()
    print(args)

    retrievervector = RetrieverVector(db=args.db)

    vector_retrieve(
        retrievervector=retrievervector,
        dataset=args.dataset,
        num=args.num,
        top_k=args.top_k,
    )

    # python vector_retriever.py --dataset rgb --db rgb_yxb --num -1 --top_k 5
    # python vector_retriever.py --dataset multihop --db multihop_yxb --num -1 --top_k 5
    # python vector_retriever.py --dataset dragonball --db dragonball_yxb --num -1 --top_k 5
