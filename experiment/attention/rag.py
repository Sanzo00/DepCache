#!/usr/bin/env python3
"""Given a data file with questions and retrieval results to use, run Bloom to get responses.

Currently supports `mosaicml/mpt-30b-instruct` and `mosaicml/mpt-30b`.

The retrieval results are used in the exact order that they're given.
"""
# from llama_index.core.utils import print_text
import argparse
import logging
import random
from data.rgb_info import get_rgb_questions_answer
from database.nebulagraph import NebulaDB
from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text

logger = logging.getLogger(__name__)
random.seed(0)

# logger = logging.getLogger(__name__)

# # 输出日志示例
# logger.info("Loading model and tokenizer...")


def retrieve(question,
             db: NebulaDB,
             entities_db: EntitiesDB,
             limit=10,
             depth=2,
             entnum=20):

    # retrieve_extract_entities
    q_embeddings = entities_db.get_embedding(question)
    ids, distances = entities_db.search(q_embeddings, limit=entnum)
    # print(f'question: {question}')
    # print(f'ids: {ids}')
    # print(f'distances: {distances}')
    similary_entities = [entities_db.id2entity[id] for id in ids]
    # print(f"similary_entities: {similary_entities}")
    entities = similary_entities

    print_text(f"question: {question}\n", color='red')
    print_text(f"entities: {entities}\n", color='red')

    all_rel_map = {}
    for entity in entities:
        rel_map = db.get_rel_map(entities=[entity], depth=depth, limit=limit)
        all_rel_map.update(rel_map)
    clean_rel_map = db.clean_rel_map(all_rel_map)

    knowledge_sequences = []

    for k, v in clean_rel_map.items():
        # print(k, type(v))
        kg_seqs = db.get_knowledge_sequence({k: v})
        knowledge_sequences.append(kg_seqs)

    # print_text(f"knowledge_sequences: {len(knowledge_sequences)}\n",
    #             color='red')

    return knowledge_sequences

    # nodes = db.build_nodes(knowledge_sequence, rel_map)


def format_llama_instruct_prompt(contexts, question):
    preamble = "[INST] <<SYS>>\nWrite a high-quality answer for the given question using only the following relevant search results.\n<</SYS>>\n\n"
    task = f"Please answer the question based on the context. The answer to the question is a word or entity. Answer directly without explanation.\nQuestion: {question}\nAnswer: "

    prompt = preamble + contexts + task

    return prompt


def graphrag(args, num=10):

    questions, answers = get_rgb_questions_answer()
    graph_db = NebulaDB("rgb2")

    questions, answers = questions[:num], answers[:num]

    entities_db: EntitiesDB = EntitiesDB(db_name='rgb_entities',
                                         entities=graph_db.entities,
                                         overwrite=False)
    datas = []
    for i, (question, answer) in enumerate(zip(questions, answers)):
        knowledge_sequences = retrieve(question,
                                       graph_db,
                                       entities_db,
                                       entnum=args.ent,
                                       limit=args.limit)
        # knowledge_sequences = [[seq + '\n' for seq in kg_seqs] for kg_seqs in knowledge_sequences]
        knowledge_sequences = [
            '\n'.join(kg_seqs) + '\n' for kg_seqs in knowledge_sequences
        ]
        contexts = []
        logger.info("knowledge_sequences")
        for i, kg_seqs in enumerate(knowledge_sequences):
            kg_seqs = kg_seqs.replace(' -', ' ').replace('_', ' ').replace('-> ', ' ').replace(' <-', ' ').replace('- ', ' ')
            contexts.append(kg_seqs)
            print(f'kg {i} has {len(kg_seqs)} seqs')
            print(kg_seqs)
            print()

        # contexts = '\n'.join(contexts)
        data = {
            "id" :i,
            "context":contexts,
            "question":question,
            "answer":answer
        }
        datas.append(data)

        # prompt = format_llama_instruct_prompt(contexts, question)

        # print_text(prompt, color='yellow')
    return datas


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--model", type=str, default="llama2:13b")
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=10,
                        help='number of triples retrieved for each entity')
    args = parser.parse_args()

    print(args)

    graphrag(args)