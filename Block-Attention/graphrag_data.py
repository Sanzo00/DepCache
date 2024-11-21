# from llama_index.core.utils import print_text
import argparse
import logging
import random  # noqa
from data.rgb_info import get_rgb_questions_answer
from database.nebulagraph import NebulaDB
from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from utils import get_accuracy, checkanswer

from chatgpt import ChatGPT
from sklearn.model_selection import train_test_split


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
        # print('graph query', entity, '\n', rel_map, '\n')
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


def graphrag(dataset='rgb', db=None, ent_num=10, limit=10, unknown=False):

    # from utils.llm_env import OllamaEnv
    from utils import create_dir
    create_dir(f'./cache/{dataset}')
    log_file = f'./cache/{dataset}/{dataset}_ent{ent_num}_limit{limit}.json'
    from utils import file_exist, read_json, save_to_json
    save_log_file = log_file

    data = []
    all_labels = []

    if file_exist(log_file):
        data = read_json(file_path=log_file)
        all_labels = [item['label'] for item in data]
        print(f"load from {log_file}")

    preamble = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nWrite a high-quality answer for the given question using only the following relevant search results.\n\n"

    query = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nPlease write a high-quantify answer for the given question using only the provided search knowledge sequences (some of which might be irrelevant). If the provided information is insufficient to answer the question, respond 'Insufficient Information'. Answer directly without explanation. The answer to the question is a word or entity.\nQuestion: {question}\nAnswer: <|eot_id|><|start_header_id|>assistant<|end_header_id|>"

    proccessed_question = set([item['question'] for item in data])
    print(f"already process {len(proccessed_question)} question")

    if dataset == 'rgb':
        questions, answers = get_rgb_questions_answer()
    elif dataset == 'tqa':
        from data.tqa_info import get_tqa_train_instances
        questions, answers, _ = get_tqa_train_instances(num_samples=6000)

        # 手动指定处理的文档范围，用于并行生成（TODO：后续可以改成一个参数）
        # questions = questions[5200:5400]
        # answers = answers[5200:5400]
        # save_log_file += '_5200-5400'
    else:
        raise NotImplementedError(f"dataset {dataset}")

    graph_db = NebulaDB(db)

    # questions, answers = questions[:5], answers[:5]

    entities_db: EntitiesDB = EntitiesDB(db_name=f'{dataset}_entities',
                                         entities=graph_db.entities,
                                         overwrite=False)
    # data = []
    gpt = ChatGPT()

    from tqdm import tqdm

    for i, (question, answer) in enumerate(
            tqdm(zip(questions, answers), total=len(questions))):
        # for i, (question, answer) in enumerate(zip(questions, answers)):
        if question in proccessed_question:
            continue
        proccessed_question.add(question)
        knowledge_sequences = retrieve(question,
                                       graph_db,
                                       entities_db,
                                       entnum=ent_num,
                                       limit=limit)
        knowledge_sequences = [[seq + '\n' for seq in kg_seqs]
                               for kg_seqs in knowledge_sequences]

        for kg_idx, kg_seqs in enumerate(knowledge_sequences):
            # kg_seqs = kg_seqs.replace(' -', ' ').replace('_', ' ').replace('-> ', ' ').replace(' <-', ' ').replace('- ', ' ')
            # contexts.append(kg_seqs)
            print(f'kg {kg_idx} has {len(kg_seqs)} seqs')
            # print(kg_seqs)
            # print()

        # prompt, generated = items[i]["prompt"], items[i]["generated"]

        knowledge_sequences_str = ''.join(
            [''.join(kg_seqs) for kg_seqs in knowledge_sequences])

        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        generate = gpt.chat(prompt)

        answer = [answer]
        label = checkanswer(generate, answer)
        all_labels.append(label)

        # print_text(f'{prompt}\n', color='yellow')
        print_text(f'{generate}\n', color='green')
        print_text(f'answer_{i}: {answer}\n', color='blue')
        print_text(f'label_{i}: {label}\n', color='blue')
        print_text(f'accuracy_{i}: {get_accuracy(all_labels)}\n', color='blue')
        print_text(f'question_{i}: {question}\n', color='blue')
        print_text(f'query_{i}: {query_}\n', color='blue')

        data.append({
            "id": i,
            "preamble": preamble,
            "context": knowledge_sequences,
            "query": query_,
            "question": question,
            "answer": answer,
            "generated": generate,
            "label": label,
            "prompt": prompt,
        })
        # prompt = format_llama_instruct_prompt(contexts, question)
        # print_text(prompt, color='yellow')
        save_to_json(file_path=save_log_file, data=data)
    accuracy = get_accuracy(all_labels)
    print_text(f"accuracy: {accuracy}\n")

    unknown_count = 0
    for i, item in enumerate(data):
        # print(len(item['label']))
        # if len(item['label']) > 1:
        if 'Insufficient Information' in item['generated']:
            print(i, item['generated'])
            unknown_count += 1
    print(f'total unknown answer is {unknown_count}')

    if not unknown:
        data = [
            item for item in data
            if 'Insufficient Information' not in item['generated']
        ]
        print(f'after filter the unknown answer last {len(data)} question.')

    return data


def split_train_test(data, data_path):
    print(f"data has {len(data)} items.")
    from utils import create_dir, save_to_json
    create_dir(data_path)
    train_data, test_data = train_test_split(data,
                                             test_size=0.4,
                                             random_state=2000)
    print(f"train samples: {len(train_data)}",
          [item['id'] for item in train_data][:10])
    print(f"test samples: {len(test_data)}",
          [item['id'] for item in test_data][:10])
    save_to_json(file_path=f'{data_path}/all.json', data=data)
    save_to_json(file_path=f'{data_path}/train.json', data=train_data)
    save_to_json(file_path=f'{data_path}/test.json', data=test_data)
    return train_data, test_data


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    logging.basicConfig(
        level=logging.INFO,
        format=
        "%(asctime)s - %(pathname)s:%(lineno)d - %(levelname)s - %(message)s")

    parser.add_argument("--model", type=str, default="llama2:13b")
    parser.add_argument("--dataset", type=str, default="rgb")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=10,
                        help='number of triples retrieved for each entity')
    args = parser.parse_args()

    if args.db is None:
        args.db = args.dataset

    print(args)

    data = graphrag(dataset=args.dataset, db=args.db, ent_num=10, limit=10)
    train_data, test_data = split_train_test(
        data, data_path=f'./cache/{args.dataset}')
