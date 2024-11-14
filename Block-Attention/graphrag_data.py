# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
from data.rgb_info import get_rgb_questions_answer
from database.nebulagraph import NebulaDB
from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text

from chatgpt import ChatGPT
from sklearn.model_selection import train_test_split


# logger = logging.getLogger(__name__)
# random.seed(0)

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


# data.append({
#     "id" :i,
#     "context":knowledge_sequences,
#     "question":question,
#     "answer":answer
# })

##################################
# <|begin_of_text|><|start_header_id|>system<|end_header_id|>

# You are an intelligent AI assistant. Please answer questions based on the user's instructions. Below are some reference documents that may help you in answering the user's question.
# - Title: Tengiz Zamtaradze
# Tengiz Zamtaradze( born Tbilisi, 2 January 1998) is a Georgian rugby union player.He plays as Hooker for Lelo Saracens in the Did 10.Played 2017 and 2018 U20 World Rugby Championships.He was called into the Georgia U20 squad for 2017 World Rugby Under 20 Championship.
# - Title: Jens Christian Berg
# Jens Christian Berg( 23 September 1775 – 4 June 1852) was a Norwegian lawyer and historian.
# <|eot_id|><|start_header_id|>user<|end_header_id|>

# Please write a high-quantify answer for the given question using only the provided search documents (some of which might be irrelevant).
# Question: Were both Jens Christian Hostrup and Tengiz Zamtaradze, born in the same place?<|eot_id|><|start_header_id|>assistant<|end_header_id|>
##################################


def graphrag(dataset='rgb', db=None, ent_num=10, limit=10):

    # from utils.llm_env import OllamaEnv
    log_file = f'./log/{dataset}_ent{ent_num}_limit{limit}.json'
    from utils import file_exist, read_json, save_to_json
    if file_exist(log_file):
        data = read_json(file_path=log_file)
        print(f"load from {log_file}")
        return data

    preamble = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nWrite a high-quality answer for the given question using only the following relevant search results.\n\n"

    query = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided search documents (some of which might be irrelevant). If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation.The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|eot_id|><|start_header_id|>assistant<|end_header_id|>"

    if dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
    else:
        raise NotImplementedError

    if db is None:
        db = dataset

    graph_db = NebulaDB(db)

    questions, answers = questions[:5], answers[:5]

    entities_db: EntitiesDB = EntitiesDB(db_name='rgb_entities',
                                         entities=graph_db.entities,
                                         overwrite=False)
    data = []
    for i, (question, answer) in enumerate(zip(questions, answers)):
        knowledge_sequences = retrieve(question,
                                       graph_db,
                                       entities_db,
                                       entnum=ent_num,
                                       limit=limit)
        knowledge_sequences = [[seq + '\n' for seq in kg_seqs]
                               for kg_seqs in knowledge_sequences]

        # contexts = []
        # logger.info("knowledge_sequences")
        for i, kg_seqs in enumerate(knowledge_sequences):
            # kg_seqs = kg_seqs.replace(' -', ' ').replace('_', ' ').replace('-> ', ' ').replace(' <-', ' ').replace('- ', ' ')
            # contexts.append(kg_seqs)
            print(f'kg {i} has {len(kg_seqs)} seqs')
            # print(kg_seqs)
            # print()

        # prompt, generated = items[i]["prompt"], items[i]["generated"]

        knowledge_sequences_str = ''.join(
            [''.join(kg_seqs) for kg_seqs in knowledge_sequences])
        
        query = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query

        gpt = ChatGPT()
        generate = gpt.chat(prompt)

        print_text(f'{prompt}\n', color='yellow')

        data.append({
            "id": i,
            "preamble": preamble,
            "context": knowledge_sequences,
            "query": query,
            "question": question,
            "answer": answer,
            "generated": generate,
            "prompt": prompt,
            "label":"none"
        })

        # prompt = format_llama_instruct_prompt(contexts, question)
        # print_text(prompt, color='yellow')

    train_data, test_data = split_train_test(data)
    save_to_json(file_path=f'train.json', data=train_data)
    save_to_json(file_path=f'test.json', data=test_data)

    return data


def split_train_test(data):
    random.shuffle(data)
    train_data, test_data = train_test_split(data, test_size=0.4, random_state=42)

    print("train samples:", len(train_data))
    print("test samples:", len(test_data))

    return train_data, test_data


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

    # graphrag(args)
    graphrag(dataset='rgb', db='rgb2', ent_num=10, limit=10)
