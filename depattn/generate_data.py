# from llama_index.core.utils import print_text
import argparse
# import logging
import random  # noqa
# from data.rgb_info import get_rgb_questions_answer
# from data.multihop_info import get_multihop_questions_answer, get_multihop_infer_questions_answer
from database.nebulagraph import NebulaDB
from database.entitiesdb import EntitiesDB
from llama_index.core.utils import print_text
from utils import get_accuracy, checkanswer
from utils import create_dir, save_to_json
from chatgpt import ChatGPT
from sklearn.model_selection import train_test_split

from utils import file_exist, read_json
from tqdm import tqdm
# import sys
# sys.path.append('.')
from prompt_template import (
    llama_preamble,
    llama_query,
    mistral_preamble,
    mistral_query,
    qwen_preamble,
    qwen_query,
    gpt_preamble,
    gpt_query,
)

# from prompt_template import llama_preamble, llama_query, mistral_preamble, mistral_query,qwen_preamble,qwen_query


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


def graphrag(model="llama",
             dataset='rgb',
             ent_num=10,
             limit=10,
             pruning=30,
             start=0,
             end=-1):
    create_dir(f'./cache/{model}')
    if pruning > 0:
        graphrag_data_file = f'./cache/{dataset}_ent{ent_num}_pruning{pruning}.json'
        log_file = f'./cache/{model}/{dataset}_ent{ent_num}_pruning{pruning}_gpt.json'
    else:
        graphrag_data_file = f'./cache/{dataset}_ent{ent_num}_limit{limit}.json'
        log_file = f'./cache/{model}/{dataset}_ent{ent_num}_limit{limit}_gpt.json'
    assert file_exist(graphrag_data_file), graphrag_data_file

    print('graphrag_data:', graphrag_data_file)

    graphrag_data = read_json(graphrag_data_file)

    if end == -1:
        end = len(graphrag_data)

    log_file += f'_{start}-{end}'

    print('save_log_file:', log_file)

    graphrag_data = graphrag_data[start:end]

    data = []
    all_labels = []

    if file_exist(log_file):
        data = read_json(file_path=log_file)
        all_labels = [item['label'] for item in data]
        print(f"load from {log_file}")

    if "llama" in model_name.lower():
        preamble = llama_preamble
        query = llama_query
    elif "mistral" in model_name.lower():
        preamble = mistral_preamble
        query = mistral_query
    elif "qwen" in model_name.lower():
        preamble = qwen_preamble
        query = qwen_query
    elif "gpt" in model_name.lower():
        preamble = gpt_preamble
        query = gpt_query
    else:
        raise NotImplementedError

    proccessed_question = set([item['question'] for item in data])
    print(f"already process {len(proccessed_question)} question")

    gpt = ChatGPT()
    # print_text(f'answer_{i}: {answer}\n', color='blue')
    # print_text(f'label_{i}: {label}\n', color='blue')
    # print_text(f'accuracy_{i}: {get_accuracy(all_labels)}\n', color='blue')

    for i, item in enumerate(tqdm(graphrag_data, total=len(graphrag_data))):
        # id = item['id']
        question = item['question']
        context = item['context']
        answer = item['answer']

        # TODO(sanzo): remove this if
        if 'context_str' not in item:
            context_str = ''.join([''.join(kg_seqs) for kg_seqs in context])
        else:
            context_str = item['context_str']

        knowledge_sequences_str = context_str

        if question in proccessed_question:
            continue
        proccessed_question.add(question)

        query_ = query.format(question=question)
        prompt = preamble + knowledge_sequences_str + query_

        retry = 3
        while retry:
            try:
                generate = gpt.chat(prompt)
                if generate is None:
                    raise ValueError("Generated output is None")
                break

            except Exception as e:
                print(
                    f"Error generating response for question '{question}': {e}"
                )
                retry -= 1
                continue  # 跳过当前循环，继续处理下一个问题

        if isinstance(answer[0], str):
            answer = [answer]

        if generate is None:
            continue
        # print(answer)
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        if i % 200 == 0:
            print_text(f'{prompt}\n', color='yellow')
        # print_text(f'question_{i}: {question}\n', color='blue')
        # print_text(f'query_{i}: {query_}\n', color='blue')
        print_text(f'response_{i}: {generate}\n', color='green')
        print_text(f'answer_{i}: {answer}\n', color='blue')
        print_text(f'label_{i}: {label}\n', color='blue')
        print_text(f'accuracy_{i}: {accuracy}\n', color='red')

        item['preamble'] = preamble
        item['query'] = query_
        item['answer'] = answer
        item['generated'] = generate
        item['label'] = label
        item['prompt'] = prompt
        item['accuracy'] = accuracy
        data.append(item)
        save_to_json(file_path=log_file, data=data)

    accuracy = get_accuracy(all_labels)
    print_text(f"accuracy: {accuracy}\n")

    return data


def split_train_test(model_name: str, data, data_path):
    print(f"data has {len(data)} items.")
    create_dir(data_path)
    train_data, test_data = train_test_split(data,
                                             test_size=0.4,
                                             random_state=2000)
    print(f"train samples: {len(train_data)}",
          [item['id'] for item in train_data][:10])
    print(f"test samples: {len(test_data)}",
          [item['id'] for item in test_data][:10])
    save_to_json(file_path=f'{data_path}/{model_name}_all.json', data=data)
    save_to_json(file_path=f'{data_path}/{model_name}_train.json',
                 data=train_data)
    save_to_json(file_path=f'{data_path}/{model_name}_test.json',
                 data=test_data)
    return train_data, test_data


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--model",
                        type=str,
                        default="/home/hdd/model/Meta-Llama-3-8B")
    # parser.add_argument("--gpt", action="store_true", help="use gpt to generate groundtruth.")
    parser.add_argument("--dataset", type=str, default="rgb")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--ent",
                        type=int,
                        default=10,
                        help="number of entities")
    parser.add_argument("--limit",
                        type=int,
                        default=30,
                        help='number of triples retrieved for each entity')
    parser.add_argument("--pruning",
                        type=int,
                        default=-1,
                        help='number of triples retrieved for each entity')

    parser.add_argument("--start",
                        type=int,
                        default=0,
                        help="number of beginning of dataset")

    parser.add_argument("--end",
                        type=int,
                        default=-1,
                        help="number of ending of dataset")
    args = parser.parse_args()

    if args.db is None:
        args.db = args.dataset

    print(args)

    model_name = args.model.split('/')[-1]
    data = graphrag(model=model_name,
                    dataset=args.dataset,
                    ent_num=args.ent,
                    limit=args.limit,
                    pruning=args.pruning,
                    start=args.start,
                    end=args.end)
