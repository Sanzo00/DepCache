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

from chatgpt import ChatGPT
from sklearn.model_selection import train_test_split

from utils import file_exist, read_json, save_to_json, create_dir
from tqdm import tqdm
import sys

sys.path.append('.')
from prompt_template import llama_preamble, llama_query, mistral_preamble, mistral_query,qwen_preamble,qwen_query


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


def graphrag(start:int,end:int,model="llama", dataset='rgb', ent_num=10, limit=10, pruning=30):

    if pruning > 0:
        graphrag_data_file = f'./cache/{dataset}_ent{ent_num}_pruning{pruning}.json'
        log_file = f'./cache/{model}/{dataset}_ent{ent_num}_pruning{pruning}_gpt.json'
    else:
        graphrag_data_file = f'./cache/{dataset}_ent{ent_num}_limit{limit}.json'
        log_file = f'./cache/{model}/{dataset}_ent{ent_num}_limit{limit}_gpt.json'
    assert file_exist(graphrag_data_file)
    graphrag_data = read_json(graphrag_data_file)

    if end == -1:
        end = len(graphrag_data)

    # 手动指定处理的文档范围，用于并行生成（TODO：后续可以改成一个参数）
    log_file += f'_{start}-{end}'
    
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

        try:
            generate = gpt.chat(prompt)

            # 如果generate为None，抛出异常
            if generate is None:
                raise ValueError("Generated output is None")

            label = checkanswer(generate, answer)
            all_labels.append(label)
            accuracy = get_accuracy(all_labels)

        except Exception as e:
            print(f"Error generating response for question '{question}': {e}")
            continue  # 跳过当前循环，继续处理下一个问题
        
        # answer = [answer]
        # print(answer)
        label = checkanswer(generate, answer)
        all_labels.append(label)
        accuracy = get_accuracy(all_labels)

        # print_text(f'{prompt}\n', color='yellow')
        print_text(f'question_{i}: {question}\n', color='blue')
        print_text(f'query_{i}: {query_}\n', color='blue')
        print_text(f'{generate}\n', color='green')
        print_text(f'label_{i}: {label}\n', color='blue')
        print_text(f'accuracy_{i}: {accuracy}\n', color='green')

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
    from utils import create_dir, save_to_json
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
                        help="number of beginning of dataset"
                        )
    
    parser.add_argument("--end",
                        type=int,
                        default=-1,
                        help="number of ending of dataset"
                        )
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
